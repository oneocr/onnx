package oneocr.onnx;

import java.nio.ByteBuffer;
import java.util.*;

import static oneocr.onnx.Protobuf.*;

/** One operation of a model. Of its attributes the integers and the texts are read. */
final class OnnxNode {
    final ByteBuffer source;
    final List<String> inputs = new ArrayList<>(), outputs = new ArrayList<>();
    final Map<String, List<Long>> attributes = new HashMap<>();
    final Map<String, String> texts = new HashMap<>();
    /** The value of a Constant. */
    OnnxWeights tensor;
    String type = "";

    OnnxNode(ByteBuffer source) {
        this.source = source;
        fields(source, (number, value, bytes) -> {
            switch (number) {
                case 1 -> inputs.add(text(bytes));
                case 2 -> outputs.add(text(bytes));
                case 4 -> type = text(bytes);
                case 5 -> attribute(bytes);
                default -> { }
            }
        });
    }

    void attribute(ByteBuffer source) {
        var name = new String[1];
        var numbers = new ArrayList<Long>();
        fields(source, (number, value, bytes) -> {
            if (number == 1) name[0] = text(bytes);
            if (number == 5) tensor = new OnnxWeights(bytes);
            if (number == 4) texts.put(name[0], text(bytes));
            if (number == 3 || number == 8 && bytes == null) numbers.add(value);
            else if (number == 8) for (var b = bytes.duplicate(); b.hasRemaining(); ) numbers.add(varint(b));
        });
        attributes.put(name[0], numbers);
    }

    boolean has(String attribute, long... values) {
        return Arrays.stream(values).boxed().toList().equals(attributes.get(attribute));
    }
}
