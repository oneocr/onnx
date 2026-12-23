package oneocr.onnx;

import java.lang.foreign.Arena;
import java.nio.ByteBuffer;

import static oneocr.onnx.FirstLayer.CHANNELS;

/**
 * How the detector wants its pixels: shifted, scaled and rounded to bytes as the first three nodes of the
 * model do it, and each square of four pixels side by side for {@link FirstLayer}.
 */
record PixelCodes(float[] mean, float[] deviation, float scale, int zero) {

    /** Bytes for a picture of this size, both sides even: [height / 2][width / 2][12]. */
    ByteBuffer of(Raster page, int width, int height, Arena arena) {
        var out = arena.allocate((long) width * height * Raster.CHANNELS, 64).asByteBuffer();
        float[] mean = repeated(this.mean, width), deviation = repeated(this.deviation, width);
        var half = width / 2 * CHANNELS;
        page.sampled(width, height, (y, row) -> {
            var codes = new byte[row.length];
            for (var i = 0; i < row.length; i++) codes[i] = (byte) Math.clamp((int) Math.rint((row[i] - mean[i]) / deviation[i] / scale) + zero, 0, 255);
            for (int x = 0, to = y / 2 * half + y % 2 * 2 * Raster.CHANNELS; x < width; x += 2, to += CHANNELS) out.put(to, codes, x * Raster.CHANNELS, 2 * Raster.CHANNELS);
        });
        return out;
    }

    static float[] repeated(float[] three, int width) {
        var out = new float[width * three.length];
        for (var i = 0; i < out.length; i++) out[i] = three[i % three.length];
        return out;
    }
}
