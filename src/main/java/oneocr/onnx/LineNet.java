package oneocr.onnx;

import java.lang.foreign.*;
import java.util.*;

import static oneocr.onnx.KernelsNative.*;

/**
 * The convolutions with which the script classifier and every recognizer begin, on native kernels of
 * our own instead of ONNX Runtime.
 *
 * <p>They are most of the work of reading a line, and nearly all of it is 3x3 with stride one. ONNX
 * Runtime computes those directly on x86; {@link Kernels} uses Winograd's algorithm, which needs a
 * quarter of the multiplications. The results differ from ONNX Runtime's by rounding only.
 *
 * <p>One instance may be used by many threads at once.
 */
final class LineNet {
    final List<LineStage> stages = new ArrayList<>();
    final Arena arena;
    final String output;
    /** The first stage in a faster form, or null. */
    final PixelStage pixels;
    int above;

    /** Takes the leading convolutions of the model. Fails on anything it does not know, and then ONNX Runtime does the whole model. */
    LineNet(OnnxFile model, Arena arena) {
        this.arena = arena;
        var layers = new ArrayDeque<>(model.nodes);
        var last = "";
        while (!layers.isEmpty() && (last.isEmpty() || layers.peek().inputs.getFirst().equals(last))
                && (layers.peek().type.equals("Conv") || layers.peek().type.equals("MaxPool"))) {
            var convolution = convolution(model, layers, 3);
            if (convolution == null) throw new IllegalArgumentException("a 3x3 convolution was expected at " + layers.peek().outputs);
            var widen = follows(layers, "Conv") && cut(layers) ? convolution(model, layers, 1) : null;
            var across = follows(layers, "MaxPool") ? pool(layers) : 0;
            var narrow = follows(layers, "Conv") && !cut(layers) ? convolution(model, layers, 1) : null;
            stages.add(new LineStage(convolution, widen, across, narrow));
            last = done;
        }
        if (stages.isEmpty()) throw new IllegalArgumentException("not a line network");
        output = last;
        pixels = PixelStage.of(stages.getFirst(), model.weights.get(model.nodes.getFirst().inputs.get(1)), arena);
    }

    /** The value that the layer taken last leaves. */
    private String done;

    static boolean follows(Deque<OnnxNode> layers, String type) {
        return !layers.isEmpty() && layers.peek().type.equals(type);
    }

    /** Whether the next layer is followed by a rectifier. */
    static boolean cut(Deque<OnnxNode> layers) {
        var two = layers.stream().limit(2).toList();
        return two.size() == 2 && two.getLast().type.equals("Relu") && two.getLast().inputs.equals(two.getFirst().outputs);
    }

    /** The next layer if it is a convolution of this size, and its rectifier, or null. */
    LineWeights convolution(OnnxFile model, Deque<OnnxNode> layers, int size) {
        var node = layers.peek();
        if (!node.has("kernel_shape", size, size)) return null;
        var first = stages.isEmpty() && size == 3 && node.has("pads", 3, 1, 3, 1);
        if (first) above = 2;
        var border = size / 2;
        if (!node.has("strides", 1, 1) || !node.has("dilations", 1, 1) || !node.has("group", 1) || !first && !node.has("pads", border, border, border, border))
            throw new IllegalArgumentException("unexpected convolution " + node.outputs);
        var cut = cut(layers);
        layers.poll();
        done = node.outputs.getFirst();
        if (cut) done = layers.poll().outputs.getFirst();
        return LineWeights.of(model.weights.get(node.inputs.get(1)), node.inputs.size() > 2 ? model.weights.get(node.inputs.get(2)) : null, cut, arena);
    }

    int pool(Deque<OnnxNode> layers) {
        var node = layers.poll();
        done = node.outputs.getFirst();
        for (var across = 1; across <= 2; across++)
            if (node.has("kernel_shape", 2, across) && node.has("strides", 2, across) && node.has("pads", 0, 0, 0, 0)) return across;
        throw new IllegalArgumentException("unexpected pool " + node.outputs);
    }

    int outputs() {
        return stages.getLast().outputs();
    }

    /** The features of a line, [1][channels][height][width]. */
    Tensor run(Raster line) {
        var buffers = LineBuffers.borrow();
        try {
            return run(line, buffers);
        } finally {
            buffers.giveBack();
        }
    }

    Tensor run(Raster line, LineBuffers buffers) {
        var at = pixels != null ? pixels.run(line, above, buffers) : stages.getFirst().run(line, above, buffers);
        for (var stage : stages.subList(1, stages.size())) at = stage.run(at, buffers);
        var out = new float[outputs() * at.height * at.width];
        gather(at.data, at.row, at.plane, outputs(), at.width, at.height, MemorySegment.ofArray(out));
        return new Tensor(out, new long[]{1, outputs(), at.height, at.width});
    }
}
