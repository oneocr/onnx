package oneocr.onnx;

import java.lang.foreign.*;
import java.util.Queue;
import java.util.concurrent.ConcurrentLinkedQueue;

/**
 * The working memory for one line: what a stage reads, what it writes, room for its tiles, and the
 * scores at the end. It grows to the longest line and is used again, because new memory costs a page
 * fault for every four kilobytes. There are as many as lines were ever read at once.
 */
final class LineBuffers {
    /** Bytes above which the memory of an unusually long line is let go. */
    static final long KEEP = 6L << 20;

    static final Queue<LineBuffers> IDLE = new ConcurrentLinkedQueue<>();

    final Room[] sides = {new Room(), new Room()};
    final Room scratch = new Room(), scores = new Room(), jobs = new Room();
    final MemorySegment job = jobs.of(Stage.LONGS * (long) Long.BYTES);

    static LineBuffers borrow() {
        var idle = IDLE.poll();
        return idle != null ? idle : new LineBuffers();
    }

    void giveBack() {
        if (sides[0].size() + sides[1].size() + scratch.size() + scores.size() <= KEEP) IDLE.add(this);
        else for (var room : new Room[]{sides[0], sides[1], scratch, scores, jobs}) room.release();
    }

    LinePlanes first(int channels, int width, int height) {
        return planes(0, channels, width, height);
    }

    LinePlanes other(LinePlanes in, int channels, int width, int height) {
        return planes(in.data == sides[0].memory ? 1 : 0, channels, width, height);
    }

    LinePlanes planes(int side, int channels, int width, int height) {
        return new LinePlanes(sides[side].of((channels + 7L) / 8 * LinePlanes.plane(width, height)), channels, width, height);
    }

    /** At least this many bytes. The first 64 are zero and stay so: the kernels read them and never write them. */
    MemorySegment scratch(long bytes) {
        return scratch.of(bytes);
    }

    MemorySegment scores(long bytes) {
        return scores.of(bytes).asSlice(0, bytes);
    }
}
