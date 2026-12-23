package oneocr.onnx;

import java.nio.*;
import java.util.*;

import static oneocr.onnx.FasterDetector.*;
import static oneocr.onnx.Protobuf.fields;

/**
 * The detector's first convolution, 7x7 in steps of two over red, green and blue, written as 4x4 in steps
 * of one over twelve channels: each square of four pixels becomes one pixel. The products and the sums
 * are the same whole numbers. ONNX Runtime needs a fifth of the time for them, because its kernels work
 * on channels four at a time and pay for every point of the filter.
 *
 * <p>The nodes before it, which prepare the pixels, are left out: {@link PixelCodes} does their work.
 */
record FirstLayer(PixelCodes codes, OnnxNode filter, String in) {
    static final int SQUARE = 2, SIDE = 7, POINTS = 4, CHANNELS = SQUARE * SQUARE * Raster.CHANNELS;

    /** Null if the model does not begin as expected. */
    static FirstLayer of(OnnxFile file, String data) {
        var filter = file.nodes.stream().filter(n -> n.type.equals("QLinearConv")).findFirst().orElse(null);
        if (filter == null || !filter.has("kernel_shape", SIDE, SIDE) || !filter.has("strides", 2, 2) || !filter.has("pads", 3, 3, 3, 3)
                || !filter.has("group", 1) || !filter.has("dilations", 1, 1)) return null;
        var chain = new ArrayList<OnnxNode>();
        for (var type : List.of("QuantizeLinear", "Div", "Sub")) {
            var value = chain.isEmpty() ? filter.inputs.getFirst() : chain.getLast().inputs.getFirst();
            var node = file.nodes.stream().filter(n -> n.outputs.contains(value)).findFirst().orElse(null);
            if (node == null || !node.type.equals(type) || file.nodes.stream().filter(n -> n.inputs.contains(value)).count() != 1) return null;
            chain.add(node);
        }
        var weights = file.weights.get(filter.inputs.get(3));
        var zeros = file.weights.get(filter.inputs.get(5));
        if (!chain.getLast().inputs.getFirst().equals(data) || weights.dims.size() != 4 || weights.dim(1) != Raster.CHANNELS
                || weights.values == null || weights.values.remaining() != weights.dim(0) * Raster.CHANNELS * SIDE * SIDE
                || !zeros.integers().stream().allMatch(z -> z == 0)) return null;
        var codes = new PixelCodes(file.weights.get(chain.get(2).inputs.get(1)).floats(), file.weights.get(chain.get(1).inputs.get(1)).floats(),
                file.weights.get(chain.get(0).inputs.get(1)).floats()[0], file.weights.get(chain.get(0).inputs.get(2)).integers().getFirst().intValue());
        return new FirstLayer(codes, filter, filter.inputs.getFirst());
    }

    /** The filters, spread over the squares. The pixels left of and above the seven that a filter covers have weight 0. */
    ByteBuffer weights(OnnxWeights old) {
        var filters = old.dim(0);
        var out = new byte[filters * CHANNELS * POINTS * POINTS];
        for (int f = 0, from = old.values.position(); f < filters; f++)
            for (var c = 0; c < Raster.CHANNELS; c++)
                for (var y = 1; y <= SIDE; y++)
                    for (var x = 1; x <= SIDE; x++, from++)
                        out[((f * CHANNELS + (y % 2 * 2 + x % 2) * Raster.CHANNELS + c) * POINTS + y / 2) * POINTS + x / 2] = old.values.get(from);
        var tensor = new Protobuf();
        for (var d : new int[]{filters, CHANNELS, POINTS, POINTS}) tensor.number(OnnxWeights.DIMS, d);
        return tensor.number(2, INT8).text(OnnxWeights.NAME, old.name).bytes(OnnxWeights.RAW, ByteBuffer.wrap(out)).done();
    }

    ByteBuffer node() {
        var node = new Protobuf();
        fields(filter.source, (number, value, bytes) -> {
            if (number != 5) node.copy(number, value, bytes);
        });
        return node.bytes(5, numbers("kernel_shape", POINTS, POINTS)).bytes(5, numbers("pads", 2, 2, 1, 1)).done();
    }
}
