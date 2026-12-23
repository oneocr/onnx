package oneocr.onnx;

import java.lang.foreign.*;

import static java.lang.foreign.ValueLayout.JAVA_FLOAT;

/**
 * The first stage of a {@link LineNet}: a 3x3 convolution of the three colours with sixteen outputs, a
 * rectifier and a pool of 2x2. With so few inputs Winograd's transforms cost more than they save, so this
 * one is computed directly, from the pixels as they lie in the line.
 */
record PixelStage(MemorySegment weights, MemorySegment bias) {
    static final int COLOURS = 3, SIDE = 3, OUTPUTS = 16, ROWS = 8;

    /** Null if the stage is not of this kind. */
    static PixelStage of(LineStage stage, OnnxWeights w, Arena arena) {
        var c = stage.convolution();
        if (c.inputs() != COLOURS || c.outputs() != OUTPUTS || !c.cut() || stage.widen() != null || stage.narrow() != null || stage.across() != 2) return null;
        var from = w.floats();
        var to = arena.allocate(from.length * (long) Float.BYTES, 64);
        // the model wants blue, green and red between 0 and 1, the line has red, green and blue up to 255
        for (var o = 0; o < OUTPUTS; o++)
            for (var colour = 0; colour < COLOURS; colour++)
                for (var y = 0; y < SIDE; y++)
                    for (var x = 0; x < SIDE; x++)
                        to.setAtIndex(JAVA_FLOAT, ((y * SIDE + x) * COLOURS + COLOURS - 1 - colour) * OUTPUTS + o, from[((o * COLOURS + colour) * SIDE + y) * SIDE + x] / 255f);
        return new PixelStage(to, c.bias());
    }

    /** {@code above} is how many rows of zeros the convolution sees above and below the line, beyond the usual one. */
    LinePlanes run(Raster line, int above, LineBuffers buffers) {
        var out = buffers.planes(0, OUTPUTS, line.width / 2, (line.height + 2 * above) / 2);
        var ring = buffers.scratch(64 + 4 * (line.width + 2L) * COLOURS * Float.BYTES).asSlice(64);
        // a few rows at a time, as the collector has to wait for a call that sees the heap
        for (var y = 0; y < out.height; y += ROWS)
            KernelsNative.pixels(MemorySegment.ofArray(line.px), weights, bias, ring, out.data, out.row, out.plane, line.width, line.height, above, y, Math.min(y + ROWS, out.height));
        return out;
    }
}
