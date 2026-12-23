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

    /** Scores that take more than this are lent from {@link #LARGE}: only CJK lines need so much, and there may be few. */
    static final long ORDINARY = 1L << 20;

    static final Queue<LineBuffers> IDLE = new ConcurrentLinkedQueue<>();
    static final Queue<Room> LARGE = new ConcurrentLinkedQueue<>();

    final Room[] sides = {new Room(), new Room()};
    final Room scratch = new Room(), scores = new Room(), notes = new Room(), jobs = new Room();
    private Room large;
    final MemorySegment job = jobs.of(Stage.LONGS * (long) Long.BYTES);

    static LineBuffers borrow() {
        var idle = IDLE.poll();
        return idle != null ? idle : new LineBuffers();
    }

    void giveBack() {
        if (large != null) LARGE.add(large);
        large = null;
        if (sides[0].size() + sides[1].size() + scratch.size() + scores.size() + notes.size() <= KEEP) IDLE.add(this);
        else close();
    }

    private void close() {
        for (var room : new Room[]{sides[0], sides[1], scratch, scores, notes, jobs}) room.release();
    }

    /** Lets go of all that are not in use. */
    static void release() {
        for (var idle = IDLE.poll(); idle != null; idle = IDLE.poll()) idle.close();
        for (var room = LARGE.poll(); room != null; room = LARGE.poll()) room.release();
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

    MemorySegment notes(long bytes) {
        return notes.of(bytes);
    }

    MemorySegment scores(long bytes) {
        if (bytes <= ORDINARY) return scores.of(bytes).asSlice(0, bytes);
        if (large == null) large = LARGE.poll();
        if (large == null) large = new Room();
        return large.of(bytes).asSlice(0, bytes);
    }
}
