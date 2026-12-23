package oneocr.onnx;

import java.nio.ByteOrder;
import java.util.*;

/**
 * One of OneOCR's networks that judge a word: shift and scale, then layers of 50, and at the end a
 * choice of two. It is small enough to be worked out here, without a session for each script.
 *
 * <p>Older model files keep the first layer in the settings of an operator that only oneocr.dll has:
 * numbers in big-endian order, back to front: 21 of another kind, the weights, two more, the bias.
 */
final class SmallNet {
    static final String PACKED = "OneOCRFeatureExtract";
    static final int AFTER = 21, BETWEEN = 2, TEXTS = 6;

    private record Layer(float[] weights, float[] bias) {}

    final float[] shift, scale;
    private final List<Layer> layers = new ArrayList<>();

    SmallNet(OnnxFile file) {
        shift = constant(file, "Add");
        scale = constant(file, "Div");
        for (var node : file.nodes) {
            if (node.type.equals(PACKED)) layers.add(unpack(file.weights.get(node.inputs.get(1))));
            if (node.type.equals("Gemm"))
                layers.add(new Layer(file.weights.get(node.inputs.get(1)).floats(), file.weights.get(node.inputs.get(2)).floats()));
        }
    }

    private static float[] constant(OnnxFile file, String operation) {
        var user = file.nodes.stream().filter(n -> n.type.equals(operation)).findFirst().orElseThrow();
        return file.producer(user.inputs.get(1)).tensor.floats();
    }

    private Layer unpack(OnnxWeights packed) {
        var numbers = new float[1][];
        Protobuf.fields(packed.source, (field, value, bytes) -> {
            if (field != TEXTS) return;
            var from = bytes.duplicate().order(ByteOrder.BIG_ENDIAN).asFloatBuffer();
            numbers[0] = new float[from.remaining() - AFTER];
            for (var i = numbers[0].length - 1; i >= 0; i--) numbers[0][i] = from.get();
        });
        var outputs = (numbers[0].length - BETWEEN) / (shift.length + 1);
        return new Layer(Arrays.copyOf(numbers[0], outputs * shift.length),
                Arrays.copyOfRange(numbers[0], outputs * shift.length + BETWEEN, numbers[0].length));
    }

    /** The probability of the second of the two choices, which is that the word is to be believed. */
    double yes(float[] features) {
        var values = new float[shift.length];
        for (var i = 0; i < values.length; i++) values[i] = (features[i] + shift[i]) / scale[i];
        for (var layer : layers) {
            var last = layer == layers.getLast();
            var next = layer.bias.clone();
            for (var row = 0; row < next.length; row++) {
                for (var i = 0; i < values.length; i++) next[row] += layer.weights[row * values.length + i] * values[i];
                if (!last) next[row] = Math.max(0, next[row]);
            }
            values = next;
        }
        return 1 / (1 + Math.exp(values[0] - values[1]));
    }
}
