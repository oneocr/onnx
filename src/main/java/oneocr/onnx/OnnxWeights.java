package oneocr.onnx;

import java.nio.*;
import java.util.*;

import static oneocr.onnx.Protobuf.*;

/** A constant tensor of a model. */
final class OnnxWeights {
    static final int DIMS = 1, FLOATS = 4, INTEGERS = 5, NAME = 8, RAW = 9;

    final ByteBuffer source;
    final List<Long> dims = new ArrayList<>(), integers = new ArrayList<>();
    String name = "";
    ByteBuffer values;

    OnnxWeights(ByteBuffer source) {
        this.source = source;
        fields(source, (number, value, bytes) -> {
            switch (number) {
                case DIMS -> {
                    if (bytes == null) dims.add(value);
                    else for (var b = bytes.duplicate(); b.hasRemaining(); ) dims.add(varint(b));
                }
                case INTEGERS -> {
                    if (bytes == null) integers.add(value);
                    else for (var b = bytes.duplicate(); b.hasRemaining(); ) integers.add(varint(b));
                }
                case NAME -> name = text(bytes);
                case FLOATS, RAW -> values = bytes;
                default -> { }
            }
        });
    }

    int dim(int axis) {
        return dims.get(axis).intValue();
    }

    /** Small numbers, where they are stored as such. */
    List<Long> integers() {
        if (integers.isEmpty()) throw new IllegalArgumentException(name + " does not hold whole numbers");
        return integers;
    }

    float[] floats() {
        var count = dims.stream().mapToInt(Long::intValue).reduce(1, (a, b) -> a * b);
        if (values == null || values.remaining() != count * 4L) throw new IllegalArgumentException(name + " does not hold floats");
        var out = new float[count];
        values.duplicate().order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(out);
        return out;
    }
}
