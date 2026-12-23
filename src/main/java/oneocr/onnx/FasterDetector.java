package oneocr.onnx;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.file.*;
import java.util.*;

import static oneocr.onnx.Protobuf.fields;

/**
 * The detector with two things written in another way that ONNX Runtime computes faster, to the same bits:
 * the first convolution (see {@link FirstLayer}) and every doubling of a picture, for which its
 * {@code Resize} on bytes takes a slow general loop. The doubled picture is put together from copies of
 * whole pixels and whole rows instead.
 */
final class FasterDetector {
    static final int GRAPH = 7, NODE = 1, INTEGER = 2, INTEGERS = 7, UINT8 = 2, INT8 = 3, INT64 = 7;
    static final String TWICE = "twice/both", ROWS = "twice/rows";

    final byte[] model;
    /** How the pixels go in, or null if the first convolution was left alone and they go in as they are. */
    final PixelCodes codes;
    private final FirstLayer first;

    FasterDetector(Path path) throws IOException {
        var file = new OnnxFile(path);
        first = FirstLayer.of(file, TextDetector.DATA);
        codes = first == null ? null : first.codes();
        var out = new Protobuf();
        fields(file.file, (number, value, bytes) -> {
            if (number == GRAPH) out.bytes(GRAPH, graph(bytes, file));
            else out.copy(number, value, bytes);
        });
        model = out.toBytes();
    }

    private ByteBuffer graph(ByteBuffer source, OnnxFile file) {
        var graph = new Protobuf();
        fields(source, (number, value, bytes) -> {
            switch (number) {
                case NODE -> node(graph, new OnnxNode(bytes), file.weights);
                case OnnxFile.INITIALIZER -> graph.bytes(number, weights(new OnnxWeights(bytes)));
                case OnnxFile.INPUT -> graph.bytes(number, input(bytes));
                default -> graph.copy(number, value, bytes);
            }
        });
        graph.bytes(OnnxFile.INITIALIZER, integers(TWICE, 1, 2, 2, 1));
        graph.bytes(OnnxFile.INITIALIZER, integers(ROWS, 0, 0, -1));
        return graph.done();
    }

    private void node(Protobuf graph, OnnxNode node, Map<String, OnnxWeights> weights) {
        if (first != null && node.outputs.equals(first.filter().outputs)) {
            graph.bytes(NODE, node("Transpose", List.of(TextDetector.DATA), first.in(), numbers("perm", 0, 3, 1, 2)));
            graph.bytes(NODE, first.node());
        } else if (doubles(node, weights)) twice(graph, node.inputs.getFirst(), node.outputs.getFirst());
        else if (first == null || !before(node)) graph.bytes(NODE, node.source);
    }

    /** The three nodes that prepare the pixels, which {@link PixelCodes} does. */
    private boolean before(OnnxNode node) {
        return node.outputs.contains(first.in()) || List.of("Sub", "Div").contains(node.type);
    }

    private ByteBuffer weights(OnnxWeights w) {
        return first != null && w.name.equals(first.filter().inputs.get(3)) ? first.weights(w) : w.source;
    }

    private ByteBuffer input(ByteBuffer source) {
        var name = new String[1];
        fields(source, (number, value, bytes) -> {
            if (number == 1) name[0] = Protobuf.text(bytes);
        });
        return first != null && name[0].equals(TextDetector.DATA) ? OnnxFile.value(TextDetector.DATA, UINT8, new long[]{1, -1, -1, FirstLayer.CHANNELS}) : source;
    }

    /** Every pixel twice along the row, then every row twice, with the channels of a pixel side by side. */
    private static void twice(Protobuf graph, String in, String out) {
        String flat = out + "/flat", size = out + "/size", twice = out + "/twice", wide = out + "/wide", rows = out + "/rows", both = out + "/both", pixels = out + "/pixels";
        graph.bytes(NODE, node("Transpose", List.of(in), flat, numbers("perm", 0, 2, 3, 1)));
        graph.bytes(NODE, node("Shape", List.of(flat), size));
        graph.bytes(NODE, node("Mul", List.of(size, TWICE), twice));
        graph.bytes(NODE, node("Concat", List.of(flat, flat), wide, number("axis", 3)));
        graph.bytes(NODE, node("Reshape", List.of(wide, ROWS), rows));
        graph.bytes(NODE, node("Concat", List.of(rows, rows), both, number("axis", 2)));
        graph.bytes(NODE, node("Reshape", List.of(both, twice), pixels));
        graph.bytes(NODE, node("Transpose", List.of(pixels), out, numbers("perm", 0, 3, 1, 2)));
        // without its rank ONNX Runtime keeps the convolutions that follow in their slow layout
        graph.bytes(OnnxFile.INNER, OnnxFile.value(out, UINT8, new long[]{-1, -1, -1, -1}));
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

    static ByteBuffer numbers(String name, long... values) {
        var attribute = new Protobuf().text(1, name);
        for (var value : values) attribute.number(8, value);
        return attribute.number(20, INTEGERS).done();
    }

    static ByteBuffer integers(String name, long... values) {
        var tensor = new Protobuf().number(OnnxWeights.DIMS, values.length).number(2, INT64);
        for (var value : values) tensor.number(7, value);
        return tensor.text(OnnxWeights.NAME, name).done();
    }
}
