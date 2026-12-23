package oneocr.onnx;

import java.util.Queue;
import java.util.concurrent.ConcurrentLinkedQueue;

/**
 * The arrays that line pictures are drawn in, used again and again. A long line takes megabytes and a
 * page has a hundred lines: made new each time they were most of the garbage of a page, and the heap
 * grew by hundreds of megabytes before the collector saw a reason to come.
 */
final class Pictures {
    /** Longer arrays are not kept. */
    static final int KEEP = 1 << 20;

    static final Queue<float[]> IDLE = new ConcurrentLinkedQueue<>();

    private Pictures() {}

    /** At least this long; what is in it is old. */
    static float[] borrow(int length) {
        var idle = IDLE.poll();
        return idle != null && idle.length >= length ? idle : new float[Math.max(length, length <= KEEP ? KEEP : 0)];
    }

    static void giveBack(Raster picture) {
        if (picture.px.length == KEEP) IDLE.add(picture.px);
    }
}
