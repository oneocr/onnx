package oneocr.onnx;

import java.lang.foreign.*;

import static java.lang.foreign.ValueLayout.JAVA_LONG;

/**
 * One call of {@link Kernels#stage}: a 3x3 convolution with what follows it up to the next one. Only
 * the convolution has to be there; {@code across} is 0 without a pool.
 */
record LineStage(LineWeights convolution, LineWeights widen, int across, LineWeights narrow) {
    /** Bytes of transformed input that one group of tiles may take, so that it stays beside the core. */
    static final int GROUP = 60_000;

    int outputs() {
        return narrow != null ? narrow.outputs() : widen != null ? widen.outputs() : convolution.outputs();
    }

    LinePlanes run(LinePlanes in, LineBuffers buffers) {
        KernelsNative.frame(in.data, in.row, in.plane, in.blocks, in.width, in.height);
        var out = out(in, buffers);
        call(in, out, (in.height + 3) / 4, 0, buffers);
        return out;
    }

    /**
     * The first stage, straight from the pixels of a line: six rows at a time are laid out as the kernels
     * want them. The whole line laid out would be the largest piece of memory of all.
     */
    LinePlanes run(Raster line, int above, LineBuffers buffers) {
        var band = buffers.first(Raster.CHANNELS, line.width, 4);
        var whole = new LinePlanes(band.data, Raster.CHANNELS, line.width, line.height + 2 * above);
        var out = out(whole, buffers);
        for (var y = 0; y < (whole.height + 3) / 4; y++) {
            KernelsNative.band(MemorySegment.ofArray(line.px), band.data, band.row, line.width, line.height, y * 4 - 1 - above);
            call(band, out, 1, y * (across > 0 ? 2L : 4L) * out.row, buffers);
        }
        return out;
    }

    private LinePlanes out(LinePlanes in, LineBuffers buffers) {
        return buffers.other(in, outputs(), across > 1 ? in.width / across : in.width, across > 0 ? in.height / 2 : in.height);
    }

    private void call(LinePlanes in, LinePlanes out, int tilesY, long below, LineBuffers buffers) {
        int tiles = (in.width + 3) / 4, n = Math.min(tiles, Math.max(8, GROUP / (Kernels.POINTS * Kernels.V * in.blocks)));
        var room = 64 + Kernels.POINTS * (long) Kernels.V * (1 + n * (in.blocks + 2L)) + 16L * n * Kernels.V * (4 + convolution.outputs() / 8);
        var values = new long[]{in.data.address(), in.row, in.plane, convolution.inputs(),
                at(convolution, false), at(convolution, true), convolution.outputs(), convolution.cut() ? 1 : 0,
                at(widen, false), at(widen, true), widen == null ? 0 : widen.outputs(), widen != null && widen.cut() ? 1 : 0, across,
                at(narrow, false), at(narrow, true), narrow == null ? 0 : narrow.outputs(),
                out.data.address() + below, out.row, out.plane, tiles, tilesY, n, buffers.scratch(room).address()};
        MemorySegment.copy(values, 0, buffers.job, JAVA_LONG, 0, Stage.LONGS);
        KernelsNative.stage(buffers.job);
    }

    static long at(LineWeights w, boolean bias) {
        return w == null ? 0 : (bias ? w.bias() : w.weights()).address();
    }
}
