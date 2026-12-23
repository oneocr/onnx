package oneocr.onnx;

import j2n.*;

import static oneocr.onnx.Winograd.*;

/**
 * The inner loops of {@link LineNet}, compiled to a native library by j2llvm. Written and debugged as
 * Java; never called on the JVM.
 *
 * <p>Pictures are [channels / 8][height + 2][width + some][8] floats with a border of one, and every
 * distance is in bytes: a row from one line to the next, a plane from one block of eight channels to
 * the next.
 */
final class Kernels {
    private Kernels() {}

    static final int V = 32, POINTS = 36;
    static final float UNCUT = Float.NEGATIVE_INFINITY;

    /**
     * A 3x3 convolution by Winograd's F(4x4, 3x3), 36 products for sixteen outputs instead of 144, and
     * at once the 1x1 convolutions and the pool that follow it.
     *
     * <p>The layers between two 3x3 convolutions have up to 512 channels. Written out, they fill the
     * caches, and with every core at work the memory cannot keep up: that was slower than ONNX Runtime.
     * So they are never written out. A few tiles are taken at a time, sixteen of the many channels are
     * worked out, pooled, and their share is added to the few channels that leave the stage.
     */
    @Export(name = "stage")
    static void stage(Address job) {
        var s = Stage.at(job);
        for (var y = 0; y < s.tilesY(); y++)
            for (var x = 0; x < s.tilesX(); x += s.chunk()) tiles(s, x, y, Math.min(s.chunk(), s.tilesX() - x));
    }

    /**
     * Scratch, for n tiles: 64 zero bytes, one tile, the transformed input, sixteen channels of products,
     * sixteen channels of pixels, the same pooled, and the convolution's own channels if a 1x1 widens them.
     */
    static void tiles(Stage s, int x, int y, int n) {
        var line = (long) n * V;
        var row = 4 * line;
        var plane = 4 * row;
        var tmp = s.scratch().add(64);
        var from = tmp.add(POINTS * V);
        var to = from.add(POINTS * line * s.blocks());
        var pixels = to.add(POINTS * line * 2);
        var pooled = pixels.add(2 * plane);
        var own = pooled.add(2 * plane);
        var corner = s.in().add(y * 4 * s.row() + x * 4L * V);
        var out = s.out().add((1L + y * s.rows()) * s.outRow() + (1L + s.columns(x)) * V);

        for (var b = 0; b < s.blocks(); b++) forward(corner.add(b * s.plane()), s.row(), from.add(b * line), s.blocks() * line, n, tmp);
        for (var o = 0; o < s.narrow() >> 3; o++)
            for (var r = 0; r < s.rows(); r++)
                spread(V8.at(s.narrowBias().add(o * V)), out.add(o * s.outPlane() + r * s.outRow()), s.columns(n));

        for (var w = 0; w < s.outputs() >> 4; w++) {
            for (var f = 0; f < POINTS; f++)
                multiply(from.add(f * s.blocks() * line), line, s.weights().add((w * (long) POINTS + f) * s.inputs() * 64), s.scratch(),
                        to.add(f * 2 * line), line, n, s.inputs(), UNCUT, false);
            var target = s.wide() > 0 ? own.add(w * 2 * plane) : pixels;
            for (var h = 0; h < 2; h++)
                backward(to.add(h * line), 2 * line, target.add(h * plane), row, s.bias().add((w * 2 + h) * V), n, Stage.floor(s.cut()), tmp);
            if (s.wide() == 0) leave(s, w, n, pixels, row, plane, pooled, out);
        }
        for (var w = 0; w < s.wide() >> 4; w++) {
            multiply(own, plane, s.wideWeights().add(w * 64L * s.outputs()), s.wideBias().add(w * 64L),
                    pixels, plane, 16 * n, s.outputs(), Stage.floor(s.wideCut()), false);
            leave(s, w, n, pixels, row, plane, pooled, out);
        }
    }

    /** Sixteen finished channels: through the pool, and then to their place or into the sums of the last 1x1. */
    static void leave(Stage s, int w, int n, Address pixels, long row, long plane, Address pooled, Address out) {
        var direct = out.add(w * 2 * s.outPlane());
        var from = pixels;
        if (s.across() > 0) {
            from = s.narrow() > 0 ? pooled : direct;
            var toRow = s.narrow() > 0 ? row : s.outRow();
            var toPlane = s.narrow() > 0 ? plane : s.outPlane();
            for (var h = 0; h < 2; h++)
                for (var r = 0; r < 2; r++) pool(pixels.add(h * plane + r * 2 * row), row, from.add(h * toPlane + r * toRow), s.columns(n), s.across());
        } else if (s.narrow() == 0)
            for (var h = 0; h < 2; h++)
                for (var r = 0; r < 4; r++)
                    for (var x = 0L; x < row; x += V) V8.at(pixels.add(h * plane + r * row + x)).to(direct.add(h * s.outPlane() + r * s.outRow() + x));
        for (var o = 0; o < s.narrow() >> 4; o++)
            for (var r = 0; r < s.rows(); r++)
                multiply(from.add(r * row), plane, s.narrowWeights().add((o * (long) s.middle() + w * 16) * 64), s.scratch(),
                        out.add(o * 2 * s.outPlane() + r * s.outRow()), s.outPlane(), s.columns(n), 16, UNCUT, true);
    }

    static void spread(V8 value, Address out, int count) {
        for (var x = 0; x < count; x++) value.to(out.add(x * V));
    }

    /** The larger of two rows, and with {@code across} 2 of two columns as well. */
    static void pool(Address in, long row, Address out, int width, int across) {
        for (var x = 0; x < width; x++) {
            var p = in.add(x * (long) across * V);
            var m = V8.at(p).max(V8.at(p.add(row)));
            if (across == 2) m = m.max(V8.at(p.add(V)).max(V8.at(p.add(row + V))));
            m.to(out.add(x * V));
        }
    }

    /** Sixteen outputs for each of {@code points} neighbouring input vectors: in x weights + bias, or added to what is there. */
    static void multiply(Address in, long inPlane, Address weights, Address bias, Address out, long outPlane, int points, int inputs, float floor, boolean add) {
        var t = 0;
        for (; t + 4 <= points; t += 4) four(in.add(t * 32L), inPlane, weights, bias, out.add(t * 32L), outPlane, inputs, floor, add);
        for (; t < points; t++) one(in.add(t * 32L), inPlane, weights, bias, out.add(t * 32L), outPlane, inputs, floor, add);
    }

    static void four(Address in, long inPlane, Address k, Address bias, Address out, long outPlane, int inputs, float floor, boolean add) {
        var lo = V8.at(bias);
        var hi = V8.at(bias.add(V));
        V8 a0 = lo, a1 = hi, b0 = lo, b1 = hi, c0 = lo, c1 = hi, d0 = lo, d1 = hi;
        if (add) {
            a0 = V8.at(out);
            b0 = V8.at(out.add(V));
            c0 = V8.at(out.add(2 * V));
            d0 = V8.at(out.add(3 * V));
            a1 = V8.at(out.add(outPlane));
            b1 = V8.at(out.add(outPlane + V));
            c1 = V8.at(out.add(outPlane + 2 * V));
            d1 = V8.at(out.add(outPlane + 3 * V));
        }
        for (var i = 0; i < inputs; i++) {
            var q = in.add((i >> 3) * inPlane + (i & 7) * 4);
            var k0 = V8.at(k);
            var k1 = V8.at(k.add(V));
            k = k.add(2 * V);
            float a = q.getFloat(), b = q.add(V).getFloat(), c = q.add(2 * V).getFloat(), d = q.add(3 * V).getFloat();
            a0 = a0.plus(k0, a);
            a1 = a1.plus(k1, a);
            b0 = b0.plus(k0, b);
            b1 = b1.plus(k1, b);
            c0 = c0.plus(k0, c);
            c1 = c1.plus(k1, c);
            d0 = d0.plus(k0, d);
            d1 = d1.plus(k1, d);
        }
        var least = V8.all(floor);
        a0.max(least).to(out);
        b0.max(least).to(out.add(V));
        c0.max(least).to(out.add(2 * V));
        d0.max(least).to(out.add(3 * V));
        a1.max(least).to(out.add(outPlane));
        b1.max(least).to(out.add(outPlane + V));
        c1.max(least).to(out.add(outPlane + 2 * V));
        d1.max(least).to(out.add(outPlane + 3 * V));
    }

    static void one(Address in, long inPlane, Address k, Address bias, Address out, long outPlane, int inputs, float floor, boolean add) {
        var a0 = V8.at(add ? out : bias);
        var a1 = V8.at(add ? out.add(outPlane) : bias.add(V));
        for (var i = 0; i < inputs; i++) {
            var a = in.add((i >> 3) * inPlane + (i & 7) * 4).getFloat();
            a0 = a0.plus(V8.at(k), a);
            a1 = a1.plus(V8.at(k.add(V)), a);
            k = k.add(2 * V);
        }
        var least = V8.all(floor);
        a0.max(least).to(out);
        a1.max(least).to(out.add(outPlane));
    }

    /** Zeros around the picture: the border, and what lies right of {@code width} up to the end of the row. */
    @Export(name = "frame")
    static void frame(Address p, long row, long plane, int blocks, int width, int height) {
        var zero = V8.all(0f);
        for (var b = 0; b < blocks; b++) {
            var q = p.add(b * plane);
            for (var x = 0L; x < row; x += V) {
                zero.to(q.add(x));
                zero.to(q.add((height + 1) * row + x));
            }
            for (var y = 1; y <= height; y++) {
                zero.to(q.add(y * row));
                for (var x = (width + 1L) * V; x < row; x += V) zero.to(q.add(y * row + x));
            }
        }
    }

    /** The greatest of {@code count} values, at least eight. */
    @Export(name = "greatest")
    static float greatest(Address p, int count) {
        V8 a = V8.at(p), b = a, c = a, d = a;
        var i = 0;
        for (; i + 32 <= count; i += 32) {
            var q = p.add(i * 4L);
            a = a.max(V8.at(q));
            b = b.max(V8.at(q.add(V)));
            c = c.max(V8.at(q.add(2 * V)));
            d = d.max(V8.at(q.add(3 * V)));
        }
        for (; i + 8 <= count; i += 8) a = a.max(V8.at(p.add(i * 4L)));
        return a.max(V8.at(p.add((count - 8) * 4L))).max(b).max(c.max(d)).greatest();
    }

    /**
     * Six rows of a line for one row of tiles: red, green and blue between 0 and 255 become blue, green
     * and red between 0 and 1, with zeros left and right of them. {@code from} is the first row, and rows
     * outside of the line are zeros.
     */
    @Export(name = "band", critical = true)
    static void band(Address pixels, Address out, long row, int width, int height, int from) {
        var zero = V8.all(0f);
        for (var i = 0; i < 6; i++) {
            var o = out.add(i * row);
            var y = from + i;
            var inside = y >= 0 && y < height ? width : 0;
            zero.to(o);
            var p = pixels.add(y * (long) width * 12);
            for (var x = 0L; x < inside; x++) {
                var q = p.add(x * 12);
                new V8(q.add(8).getFloat() / 255f, q.add(4).getFloat() / 255f, q.getFloat() / 255f, 0f, 0f, 0f, 0f, 0f).to(o.add((x + 1) * V));
            }
            for (var x = (inside + 1L) * V; x < row; x += V) zero.to(o.add(x));
        }
    }

    /** The picture inside the border, one channel after the other. */
    @Export(name = "gather", critical = true)
    static void gather(Address in, long row, long plane, int channels, int width, int height, Address out) {
        for (var c = 0; c < channels; c++)
            for (var y = 0; y < height; y++) {
                var p = in.add((c >> 3) * plane + (y + 1) * row + V + (c & 7) * 4);
                var o = out.add((c * (long) height + y) * width * 4);
                for (var x = 0L; x < width; x++) o.add(x * 4).putFloat(p.add(x * V).getFloat());
            }
    }

    /** See {@link Softmax#soften}. */
    @Export(name = "soften")
    static float soften(Address p, int count, float top, float least, Address found) {
        return Softmax.soften(p, count, top, least, found);
    }

    /** See {@link Colours#pixels}. */
    @Export(name = "pixels", critical = true)
    static void pixels(Address px, Address weights, Address bias, Address ring, Address out, long outRow, long outPlane, int width, int height, int above, int from, int to) {
        Colours.pixels(px, weights, bias, ring, out, outRow, outPlane, width, height, above, from, to);
    }

    /** Where the greatest of {@code count} values is, at least eight; {@code likely} is looked at first. */
    @Export(name = "best")
    static int best(Address p, int count, int likely) {
        var top = greatest(p, count);
        if (p.add(likely * 4L).getFloat() == top) return likely;
        for (var i = 0; i < count; i++) if (p.add(i * 4L).getFloat() == top) return i;
        return likely;
    }
}
