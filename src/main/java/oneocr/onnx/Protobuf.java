package oneocr.onnx;

import java.io.ByteArrayOutputStream;
import java.nio.*;
import java.nio.charset.StandardCharsets;

/** As much of the protobuf wire format as an ONNX file uses: reading fields in order, and writing them. */
final class Protobuf {
    interface Field {
        /** {@code bytes} is null for a number, and otherwise a view of the field's content. */
        void of(int number, long value, ByteBuffer bytes);
    }

    final ByteArrayOutputStream out = new ByteArrayOutputStream();

    static void fields(ByteBuffer source, Field each) {
        var b = source.duplicate().order(ByteOrder.LITTLE_ENDIAN);
        while (b.hasRemaining()) {
            var key = varint(b);
            var number = (int) (key >>> 3);
            switch ((int) key & 7) {
                case 0 -> each.of(number, varint(b), null);
                case 1 -> each.of(number, b.getLong(), null);
                case 5 -> each.of(number, b.getInt(), null);
                case 2 -> {
                    var size = (int) varint(b);
                    var view = b.slice(b.position(), size).order(ByteOrder.LITTLE_ENDIAN);
                    b.position(b.position() + size);
                    each.of(number, 0, view);
                }
                default -> throw new IllegalArgumentException("not an ONNX file");
            }
        }
    }

    static long varint(ByteBuffer b) {
        var value = 0L;
        for (var shift = 0; ; shift += 7) {
            var x = b.get();
            value |= (x & 127L) << shift;
            if (x >= 0) return value;
        }
    }

    static String text(ByteBuffer b) {
        return StandardCharsets.UTF_8.decode(b.duplicate()).toString();
    }

    Protobuf number(int field, long value) {
        write((long) field << 3);
        write(value);
        return this;
    }

    Protobuf copy(int field, long value, ByteBuffer content) {
        return content == null ? number(field, value) : bytes(field, content);
    }

    Protobuf bytes(int field, ByteBuffer content) {
        var copy = new byte[content.remaining()];
        content.duplicate().get(copy);
        write((long) field << 3 | 2);
        write(copy.length);
        out.writeBytes(copy);
        return this;
    }

    Protobuf text(int field, String value) {
        return bytes(field, StandardCharsets.UTF_8.encode(value));
    }

    void write(long value) {
        for (; (value & ~127L) != 0; value >>>= 7) out.write((int) value & 127 | 128);
        out.write((int) value);
    }

    byte[] toBytes() {
        return out.toByteArray();
    }

    ByteBuffer done() {
        return ByteBuffer.wrap(toBytes());
    }
}
