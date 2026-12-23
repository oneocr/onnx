package oneocr.onnx;

import java.util.*;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.stream.IntStream;

/**
 * The arrays that line pictures are drawn in, used again and again. A long line takes megabytes and a
 * page has a hundred lines: made new each time they were most of the garbage of a page, and the heap
 * grew by hundreds of megabytes before the collector saw a reason to come. They come in lengths just
 * under powers of two, so that a short line does not hold the array of a long one, and an array with its
 * header fills whole regions of the heap.
 */
final class Pictures {
    /** Between two to the power of these; longer arrays are not kept. */
    static final int SHORTEST = 15, LONGEST = 20, HEADER = 4;

    static final List<Queue<float[]>> IDLE = IntStream.rangeClosed(0, LONGEST).<Queue<float[]>>mapToObj(i -> new ConcurrentLinkedQueue<>()).toList();

    private Pictures() {}

    /** At least this long; what is in it is old. */
    static float[] borrow(int length) {
        var power = Math.max(SHORTEST, Integer.SIZE - Integer.numberOfLeadingZeros(length + HEADER - 1));
        if (power > LONGEST) return new float[length];
        var idle = IDLE.get(power).poll();
        return idle != null ? idle : new float[(1 << power) - HEADER];
    }

    static void giveBack(Raster picture) {
        var length = picture.px.length + HEADER;
        if (Integer.bitCount(length) == 1 && length >= 1 << SHORTEST && length <= 1 << LONGEST) IDLE.get(Integer.numberOfTrailingZeros(length)).add(picture.px);
    }

    /** Lets go of all that are not in use. */
    static void release() {
        IDLE.forEach(Queue::clear);
    }

    /** A piece of a picture, {@code width} columns from {@code from} on, in an array to be given back. */
    static Raster columns(Raster picture, int from, int width) {
        var out = borrow(width * picture.height * Raster.CHANNELS);
        for (var y = 0; y < picture.height; y++)
            System.arraycopy(picture.px, (y * picture.width + from) * Raster.CHANNELS, out, y * width * Raster.CHANNELS, width * Raster.CHANNELS);
        return new Raster(width, picture.height, out);
    }
}
