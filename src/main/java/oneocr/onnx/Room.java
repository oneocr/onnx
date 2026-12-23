package oneocr.onnx;

import java.lang.foreign.*;

/** Native memory that grows when more is asked for. The old piece is given back at once, not when the collector comes round to it. */
final class Room {
    MemorySegment memory = MemorySegment.NULL;
    private Arena arena;

    /** At least this many bytes; what was in them is lost when the room had to grow. */
    MemorySegment of(long bytes) {
        if (memory.byteSize() >= bytes) return memory;
        release();
        arena = Arena.ofShared();
        return memory = arena.allocate(bytes + bytes / 8, 64);
    }

    long size() {
        return memory.byteSize();
    }

    void release() {
        if (arena != null) arena.close();
        arena = null;
        memory = MemorySegment.NULL;
    }
}
