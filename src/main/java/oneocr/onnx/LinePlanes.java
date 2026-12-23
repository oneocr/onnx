package oneocr.onnx;

import java.lang.foreign.MemorySegment;

/** Where a {@link LineNet} step finds or leaves its values: blocks of eight channels, each a picture with a border of one. */
final class LinePlanes {
    final MemorySegment data;
    final int blocks, width, height;
    final long row, plane;

    /** Rows have room for the whole tiles that a stage writes, which reach up to four columns beyond the picture. */
    LinePlanes(MemorySegment data, int channels, int width, int height) {
        this.data = data;
        this.blocks = (channels + 7) / 8;
        this.width = width;
        this.height = height;
        this.row = row(width);
        this.plane = plane(width, height);
    }

    static long row(int width) {
        return ((width + 3) / 4 * 4 + 4L) * Kernels.V;
    }

    static long plane(int width, int height) {
        return ((height + 3) / 4 * 4 + 2) * row(width);
    }
}
