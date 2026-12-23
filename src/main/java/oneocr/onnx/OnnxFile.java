package oneocr.onnx;

import java.io.IOException;
import java.nio.*;
import java.nio.file.*;
import java.util.*;

import static oneocr.onnx.Protobuf.*;

/** The nodes and weights of an ONNX file, read without a protobuf library, and a way to cut the end off as a model of its own. */
final class OnnxFile {
    static final int GRAPH = 7, NODE = 1, NAME = 2, INITIALIZER = 5, INPUT = 11, OUTPUT = 12, INNER = 13, FLOAT = 1;

    final ByteBuffer file;
    final List<OnnxNode> nodes = new ArrayList<>();
    final Map<String, OnnxWeights> weights = new HashMap<>();

    OnnxFile(Path path) throws IOException {
        file = ByteBuffer.wrap(Files.readAllBytes(path));
        fields(file, (number, value, bytes) -> {
            if (number == GRAPH) fields(bytes, (n, v, b) -> {
                if (n == NODE) nodes.add(new OnnxNode(b));
                if (n == INITIALIZER) {
                    var w = new OnnxWeights(b);
                    weights.put(w.name, w);
                }
            });
        });
    }

    OnnxNode producer(String value) {
        return nodes.stream().filter(n -> n.outputs.contains(value)).findFirst()
                .orElseThrow(() -> new IllegalArgumentException("the model has no value " + value));
    }

    /**
     * The model that computes {@code outputs} from {@code input}, which is some value inside this one.
     * Nodes and weights are copied as they are; only what the outputs need is kept.
     */
    byte[] after(String input, long[] shape, String... outputs) {
        var needed = new LinkedHashSet<OnnxNode>();
        var open = new ArrayDeque<>(List.of(outputs));
        var used = new LinkedHashSet<String>();
        while (!open.isEmpty()) {
            var value = open.pop();
            if (value.isEmpty() || value.equals(input) || !used.add(value) || weights.containsKey(value)) continue;
            var node = producer(value);
            if (needed.add(node)) open.addAll(node.inputs);
        }
        var graph = new Protobuf();
        for (var node : nodes) if (needed.contains(node)) graph.bytes(NODE, node.source);
        graph.text(NAME, "tail");
        for (var name : used) if (weights.containsKey(name)) graph.bytes(INITIALIZER, weights.get(name).source);
        graph.bytes(INPUT, value(input, shape));
        for (var name : outputs) graph.bytes(OUTPUT, value(name, null));

        var model = new Protobuf();
        fields(file, (number, v, bytes) -> {
            if (number == GRAPH) model.bytes(GRAPH, graph.done());
            else model.copy(number, v, bytes);
        });
        return model.toBytes();
    }

    static ByteBuffer value(String name, long[] shape) {
        return value(name, FLOAT, shape);
    }

    /** A ValueInfoProto; a negative dimension is one that varies. */
    static ByteBuffer value(String name, int type, long[] shape) {
        var tensor = new Protobuf().number(1, type);
        if (shape != null) {
            var dims = new Protobuf();
            for (var d : shape) dims.bytes(1, d < 0 ? new Protobuf().done() : new Protobuf().number(1, d).done());
            tensor.bytes(2, dims.done());
        }
        return new Protobuf().text(1, name).bytes(2, new Protobuf().bytes(1, tensor.done()).done()).done();
    }
}
