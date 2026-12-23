package oneocr.onnx;

import j2n.Address;

import static oneocr.onnx.Kernels.V;

/** The transforms of Winograd's F(4x4, 3x3), after Lavin and Gray, "Fast Algorithms for Convolutional Neural Networks". */
final class Winograd {
    private Winograd() {}

    /** One row of 6x6 tiles, four apart, into 36 planes of {@code freq} bytes: Winograd F(4x4, 3x3), the way in. */
    static void forward(Address in, long row, Address out, long freq, int tiles, Address tmp) {
        for (var t = 0; t < tiles; t++) {
            var p = in.add(t * 4L * V);
            var o = out.add(t * (long) V);
            for (var x = 0; x < 6; x++) in6(p.add(x * V), row, tmp.add(x * V), 6 * V);
            for (var y = 0; y < 6; y++) in6(tmp.add(y * 6 * V), V, o.add(y * 6 * freq), freq);
        }
    }

    static void in6(Address p, long s, Address o, long d) {
        V8 a = V8.at(p), b = V8.at(p.add(s)), c = V8.at(p.add(2 * s)), e = V8.at(p.add(3 * s)), f = V8.at(p.add(4 * s)), g = V8.at(p.add(5 * s));
        V8 m = f.plus(c, -4f), n = e.plus(b, -4f), q = f.minus(c), r = e.minus(b);
        f.plus(a, 4f).plus(c, -5f).to(o);
        m.plus(n).to(o.add(d));
        m.minus(n).to(o.add(2 * d));
        q.plus(r, 2f).to(o.add(3 * d));
        q.plus(r, -2f).to(o.add(4 * d));
        g.plus(b, 4f).plus(e, -5f).to(o.add(5 * d));
    }

    /** The way back: 36 planes into one row of 4x4 tiles, with the bias added and cut off below {@code floor}. */
    static void backward(Address in, long freq, Address out, long row, Address bias, int tiles, float floor, Address tmp) {
        var b = V8.at(bias);
        var least = V8.all(floor);
        for (var t = 0; t < tiles; t++) {
            var p = in.add(t * (long) V);
            var o = out.add(t * 4L * V);
            for (var x = 0; x < 6; x++) out4(p.add(x * freq), 6 * freq, tmp.add(x * V), 6 * V, b, least, false);
            for (var y = 0; y < 4; y++) out4(tmp.add(y * 6 * V), V, o.add(y * row), V, b, least, true);
        }
    }

    static void out4(Address p, long s, Address o, long d, V8 bias, V8 least, boolean last) {
        V8 a = V8.at(p), b = V8.at(p.add(s)), c = V8.at(p.add(2 * s)), e = V8.at(p.add(3 * s)), f = V8.at(p.add(4 * s)), g = V8.at(p.add(5 * s));
        V8 m = b.plus(c), n = b.minus(c), q = e.plus(f), r = e.minus(f);
        end(a.plus(m).plus(q), bias, least, last).to(o);
        end(n.plus(r, 2f), bias, least, last).to(o.add(d));
        end(m.plus(q, 4f), bias, least, last).to(o.add(2 * d));
        end(n.plus(r, 8f).plus(g), bias, least, last).to(o.add(3 * d));
    }

    static V8 end(V8 x, V8 bias, V8 least, boolean last) {
        return last ? x.plus(bias).max(least) : x;
    }
}
