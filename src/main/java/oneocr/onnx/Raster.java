package oneocr.onnx;

import java.awt.image.BufferedImage;
import java.awt.image.DataBufferByte;
import java.awt.image.DataBufferInt;
import java.awt.image.PixelInterleavedSampleModel;
import java.awt.image.SinglePixelPackedSampleModel;

/**
 * An image as interleaved red, green and blue between 0 and 255. A page is kept as bytes, a quarter of
 * the memory of floats; what is worked out from it (a resized page, a line) is floats, which is what
 * the models want.
 */
public final class Raster {
    public static final int CHANNELS = 3;

    /** Pixels above which a whole-image copy is split across threads. */
    static final int PARALLEL_FLOOR = 1 << 17;

    final int width, height;
    /** One of the two is null. */
    final float[] px;
    final byte[] bytes;

    Raster(int width, int height, float[] px) {
        this(width, height, px, null);
    }

    Raster(int width, int height, byte[] bytes) {
        this(width, height, null, bytes);
    }

    private Raster(int width, int height, float[] px, byte[] bytes) {
        this.width = width;
        this.height = height;
        this.px = px;
        this.bytes = bytes;
    }

    private float at(int i) {
        return bytes != null ? bytes[i] & 0xFF : px[i];
    }

    float[] floats() {
        if (px != null) return px;
        var out = new float[bytes.length];
        for (var i = 0; i < out.length; i++) out[i] = at(i);
        return out;
    }

    public int width() {
        return width;
    }

    public int height() {
        return height;
    }

    /**
     * Reads a {@link BufferedImage}.
     *
     * <p>Where the image's own storage is already interleaved bytes or packed ints in sRGB, the
     * bands are read straight out of the data buffer. {@code getRGB} is the general path and goes
     * through the colour model one pixel at a time; it stays as the fallback, and it is what
     * decides the answer for anything unusual — a grayscale or CMYK image, a non-sRGB colour space,
     * premultiplied alpha, an indexed palette — where a direct read would not give the same
     * numbers. The two paths are asserted equal by {@code RasterProbe}.
     */
    public static Raster of(BufferedImage image) {
        var direct = direct(image);
        return direct != null ? direct : viaColorModel(image);
    }

    static Raster viaColorModel(BufferedImage image) {
        var w = image.getWidth();
        var h = image.getHeight();
        var argb = image.getRGB(0, 0, w, h, null, 0, w);
        var px = new byte[w * h * CHANNELS];
        rows(h, w, y -> {
            for (var x = 0; x < w; x++) {
                var i = y * w + x;
                var p = argb[i];
                px[i * CHANNELS] = (byte) (p >> 16);
                px[i * CHANNELS + 1] = (byte) (p >> 8);
                px[i * CHANNELS + 2] = (byte) p;
            }
        });
        return new Raster(w, h, px);
    }

    /** Null when this image's storage is not one we can read without the colour model. */
    static Raster direct(BufferedImage image) {
        var model = image.getColorModel();
        if (image.isAlphaPremultiplied() || !model.getColorSpace().isCS_sRGB()) return null;

        var raster = image.getRaster();
        var w = image.getWidth();
        var h = image.getHeight();
        if (raster.getWidth() != w || raster.getHeight() != h) return null;

        var sampleModel = raster.getSampleModel();
        var buffer = raster.getDataBuffer();
        if (buffer.getNumBanks() != 1) return null;
        var origin = buffer.getOffset();
        var px = new byte[w * h * CHANNELS];

        if (sampleModel instanceof PixelInterleavedSampleModel interleaved
                && buffer instanceof DataBufferByte bytes && interleaved.getNumBands() >= CHANNELS) {
            var data = bytes.getData();
            var stride = interleaved.getScanlineStride();
            var pixelStride = interleaved.getPixelStride();
            var offsets = interleaved.getBandOffsets();
            rows(h, w, y -> {
                var source = origin + y * stride;
                var target = y * w * CHANNELS;
                for (var x = 0; x < w; x++) {
                    var at = source + x * pixelStride;
                    px[target + x * CHANNELS] = data[at + offsets[0]];
                    px[target + x * CHANNELS + 1] = data[at + offsets[1]];
                    px[target + x * CHANNELS + 2] = data[at + offsets[2]];
                }
            });
            return new Raster(w, h, px);
        }

        if (sampleModel instanceof SinglePixelPackedSampleModel packed
                && buffer instanceof DataBufferInt ints && packed.getNumBands() >= CHANNELS) {
            var data = ints.getData();
            var stride = packed.getScanlineStride();
            var masks = packed.getBitMasks();
            var shifts = packed.getBitOffsets();
            if (masks[0] >>> shifts[0] != 0xFF || masks[1] >>> shifts[1] != 0xFF
                    || masks[2] >>> shifts[2] != 0xFF) return null;
            rows(h, w, y -> {
                var source = origin + y * stride;
                var target = y * w * CHANNELS;
                for (var x = 0; x < w; x++) {
                    var p = data[source + x];
                    px[target + x * CHANNELS] = (byte) (p >>> shifts[0]);
                    px[target + x * CHANNELS + 1] = (byte) (p >>> shifts[1]);
                    px[target + x * CHANNELS + 2] = (byte) (p >>> shifts[2]);
                }
            });
            return new Raster(w, h, px);
        }
        return null;
    }

    public Raster resize(int w, int h) {
        return Resampler.resize(this, w, h);
    }

    public Raster crop(int x0, int y0, int x1, int y1) {
        var left = Math.max(0, Math.min(x0, width));
        var top = Math.max(0, Math.min(y0, height));
        var right = Math.max(left + 1, Math.min(x1, width));
        var bottom = Math.max(top + 1, Math.min(y1, height));
        var w = right - left;
        var h = bottom - top;
        if (bytes != null) {
            var out = new byte[w * h * CHANNELS];
            for (var y = 0; y < h; y++) System.arraycopy(bytes, ((top + y) * width + left) * CHANNELS, out, y * w * CHANNELS, w * CHANNELS);
            return new Raster(w, h, out);
        }
        var out = new float[w * h * CHANNELS];
        for (var y = 0; y < h; y++) System.arraycopy(px, ((top + y) * width + left) * CHANNELS, out, y * w * CHANNELS, w * CHANNELS);
        return new Raster(w, h, out);
    }

    /** Resized by mixing the four pixels around each place, with no smoothing before: what the detector was trained on, and what oneocr.dll does, value for value. */
    Raster sampled(int toWidth, int toHeight) {
        var out = new float[toWidth * toHeight * CHANNELS];
        sampled(toWidth, toHeight, (y, row) -> System.arraycopy(row, 0, out, y * row.length, row.length));
        return new Raster(toWidth, toHeight, out);
    }

    interface Row {
        /** Row {@code y}, in an array that is written over afterwards. */
        void put(int y, float[] row);
    }

    /** The same, handing each row to {@code out}, on several threads. */
    void sampled(int toWidth, int toHeight, Row out) {
        double stepX = (double) width / toWidth, stepY = (double) height / toHeight;
        var x0 = new int[toWidth];
        var fx = new float[toWidth];
        for (var x = 0; x < toWidth; x++) {
            var u = Math.clamp((x + 0.5) * stepX - 0.5, 0, width - 1);
            x0[x] = Math.min((int) u, Math.max(0, width - 2));
            fx[x] = (float) (u - x0[x]);
        }
        var next = width > 1 ? CHANNELS : 0;
        rows(toHeight, toWidth, y -> {
            var v = Math.clamp((y + 0.5) * stepY - 0.5, 0, height - 1);
            int above = Math.min((int) v, Math.max(0, height - 2)), below = Math.min(above + 1, height - 1);
            var fy = (float) (v - above);
            var row = new float[toWidth * CHANNELS];
            for (int x = 0, to = 0; x < toWidth; x++) {
                int p = (above * width + x0[x]) * CHANNELS, q = (below * width + x0[x]) * CHANNELS;
                for (var c = 0; c < CHANNELS; c++, p++, q++, to++) {
                    var upper = mix(at(p), at(p + next), fx[x]);
                    row[to] = mix(upper, mix(at(q), at(q + next), fx[x]), fy);
                }
            }
            out.put(y, row);
        });
    }

    /**
     * A line, level and {@code h} high, taken from the page in one step by mixing the four pixels around
     * each place, in an array to be given back to {@link Pictures}. A vertical line is turned a quarter counter-clockwise, so that it runs to the right as well, and a flipped one is turned round.
     */
    Raster line(LineShape line, int w, int h) {
        var box = line.box();
        var out = Pictures.borrow(w * h * CHANNELS);
        double cos = Math.cos(line.slope()), sin = Math.sin(line.slope());
        for (var y = 0; y < h; y++)
            for (var x = 0; x < w; x++) {
                double along = (x + 0.5) / w, down = (y + 0.5) / h;
                if (line.flipped()) {
                    along = 1 - along;
                    down = 1 - down;
                }
                var off = line.off(along);
                double u = line.vertical() ? box.right() - down * box.width() + off : box.x() + along * box.width();
                double v = line.vertical() ? box.y() + along * box.height() : box.y() + down * box.height() + off;
                double sx = Math.clamp(u * cos - v * sin - 0.5, 0, width - 1), sy = Math.clamp(v * cos + u * sin - 0.5, 0, height - 1);
                int x0 = (int) sx, y0 = (int) sy, x1 = Math.min(x0 + 1, width - 1), y1 = Math.min(y0 + 1, height - 1);
                float fx = (float) (sx - x0), fy = (float) (sy - y0);
                for (var c = 0; c < CHANNELS; c++) {
                    float a = at(x0, y0, c), b = at(x1, y0, c), d = at(x0, y1, c), e = at(x1, y1, c);
                    var upper = a + (b - a) * fx;
                    out[(y * w + x) * CHANNELS + c] = upper + (d + (e - d) * fx - upper) * fy;
                }
            }
        return new Raster(w, h, out);
    }

    private float at(int x, int y, int channel) {
        return at((y * width + x) * CHANNELS + channel);
    }

    private static float mix(float a, float b, float part) {
        return a + (b - a) * part;
    }

    /**
     * Rotates by a multiple of 90 degrees counter-clockwise. Source rows are independent — for a
     * quarter turn each one becomes a column of the output — so this splits across threads. The
     * orientation search does four of these on a whole page.
     */
    public Raster rotateCcw(int degrees) {
        var angle = ((degrees % 360) + 360) % 360;
        if (angle == 0) return this;
        var swapped = angle != 180;
        var w = swapped ? height : width;
        var h = swapped ? width : height;
        var floats = px != null ? new float[w * h * CHANNELS] : null;
        var whole = px == null ? new byte[w * h * CHANNELS] : null;
        rows(height, width, y -> {
            for (var x = 0; x < width; x++) {
                var tx = switch (angle) {
                    case 90 -> y;
                    case 180 -> width - 1 - x;
                    default -> height - 1 - y;
                };
                var ty = switch (angle) {
                    case 90 -> width - 1 - x;
                    case 180 -> height - 1 - y;
                    default -> x;
                };
                var from = (y * width + x) * CHANNELS;
                var to = (ty * w + tx) * CHANNELS;
                for (var c = 0; c < CHANNELS; c++)
                    if (px != null) floats[to + c] = px[from + c];
                    else whole[to + c] = bytes[from + c];
            }
        });
        return px != null ? new Raster(w, h, floats) : new Raster(w, h, whole);
    }

    /** Runs {@code body} over every source row, splitting across threads only when it pays. */
    static void rows(int height, int width, java.util.function.IntConsumer body) {
        if ((long) height * width >= PARALLEL_FLOOR) Workers.split(height, body);
        else for (var y = 0; y < height; y++) body.accept(y);
    }
}
