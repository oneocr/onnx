package oneocr.onnx;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.file.*;
import java.util.*;

import static oneocr.onnx.Protobuf.fields;

/**
 * The detector with every doubling of a picture written in another way. ONNX Runtime computes
 * {@code Resize} on bytes in a slow general loop, a sixth of the detector's work. Four copies on top of
 * each other, folded out by {@code DepthToSpace}, are the same picture bit for bit: each pixel comes
 * out as a square of four.
 */
final class FasterUpsampling {
    static final int GRAPH = 7, NODE = 1, INTEGER = 2, STRING = 3;

    private FasterUpsampling() {}

    static byte[] of(Path path) throws IOException {
        var weights = new OnnxFile(path).weights;
        var model = new Protobuf();
        fields(ByteBuffer.wrap(Files.readAllBytes(path)), (number, value, bytes) -> {
            if (number == GRAPH) model.bytes(GRAPH, graph(bytes, weights));
            else model.copy(number, value, bytes);
        });
        return model.toBytes();
    }

    static ByteBuffer graph(ByteBuffer source, Map<String, OnnxWeights> weights) {
        var graph = new Protobuf();
        fields(source, (number, value, bytes) -> {
            var node = number == NODE ? new OnnxNode(bytes) : null;
            if (node == null || !doubles(node, weights)) {
                graph.copy(number, value, bytes);
                return;
            }
            String in = node.inputs.getFirst(), out = node.outputs.getFirst(), four = out + "/four";
            graph.bytes(NODE, node("Concat", List.of(in, in, in, in), four, number("axis", 1)));
            graph.bytes(NODE, node("DepthToSpace", List.of(four), out, number("blocksize", 2), text("mode", "DCR")));
        });
        return graph.done();
    }

    /** Whether this is a Resize that repeats every row and every column once. */
    static boolean doubles(OnnxNode node, Map<String, OnnxWeights> weights) {
        if (!node.type.equals("Resize") || node.inputs.size() != 3) return false;
        var scales = weights.get(node.inputs.get(2));
        return scales != null && Arrays.equals(scales.floats(), new float[]{1, 1, 2, 2})
                && "nearest".equals(node.texts.get("mode")) && "floor".equals(node.texts.get("nearest_mode"))
                && "asymmetric".equals(node.texts.get("coordinate_transformation_mode"));
    }

    static ByteBuffer node(String type, List<String> inputs, String output, ByteBuffer... attributes) {
        var node = new Protobuf();
        for (var input : inputs) node.text(1, input);
        node.text(2, output).text(3, output + "/" + type).text(4, type);
        for (var attribute : attributes) node.bytes(5, attribute);
        return node.done();
    }

    static ByteBuffer number(String name, long value) {
        return new Protobuf().text(1, name).number(3, value).number(20, INTEGER).done();
    }

    static ByteBuffer text(String name, String value) {
        return new Protobuf().text(1, name).text(4, value).number(20, STRING).done();
    }
}
