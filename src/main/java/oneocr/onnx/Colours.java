package oneocr.onnx;

import j2n.Address;

import static oneocr.onnx.Kernels.V;

/** The inner loops of {@link PixelStage}, for {@link Kernels#pixels}. */
final class Colours {
    private Colours() {}

    /**
     * Rows {@code from} to {@code to} of the output. Four rows of pixels are kept in
     * {@code ring}, with a pixel of zeros at either end; two rows and two columns are worked out together,
     * and only the greatest of the four is stored.
     */
    static void pixels(Address px, Address weights, Address bias, Address ring, Address out, long outRow, long outPlane, int width, int height, int above, int from, int to) {
        var stride = (width + 2) * 12L;
        for (var y = from; y < to; y++) {
            var top = 2 * y - above - 1;
            for (var r = y == from ? top : top + 2; r < top + 4; r++) take(px, r, width, height, ring.add((r & 3) * stride));
            Address a = ring.add((top & 3) * stride), b = ring.add((top + 1 & 3) * stride), c = ring.add((top + 2 & 3) * stride), d = ring.add((top + 3 & 3) * stride);
            for (var x = 0; x < width / 2; x++) square(a, b, c, d, x * 24L, weights, bias, out.add((1L + y) * outRow + (1L + x) * V), outPlane);
        }
    }

    static void take(Address px, int row, int width, int height, Address to) {
        for (var i = 0; i < 3; i++) {
            to.add(i * 4L).putFloat(0);
            to.add((width * 3L + 3 + i) * 4).putFloat(0);
        }
        var inside = row >= 0 && row < height;
        var p = px.add(row * (long) width * 12);
        for (var i = 0L; i < width * 3L; i++) to.add((i + 3) * 4).putFloat(inside ? p.add(i * 4).getFloat() : 0f);
    }

    static void square(Address a, Address b, Address c, Address d, long x, Address k, Address bias, Address out, long outPlane) {
        var lo = V8.at(bias);
        var hi = V8.at(bias.add(V));
        V8 p0 = lo, p1 = hi, q0 = lo, q1 = hi, r0 = lo, r1 = hi, s0 = lo, s1 = hi;
        for (var y = 0; y < 3; y++) {
            var upper = (y == 0 ? a : y == 1 ? b : c).add(x);
            var lower = (y == 0 ? b : y == 1 ? c : d).add(x);
            for (var i = 0; i < 9; i++) {
                var k0 = V8.at(k);
                var k1 = V8.at(k.add(V));
                k = k.add(2 * V);
                float p = upper.add(i * 4).getFloat(), q = upper.add(i * 4 + 12).getFloat(), r = lower.add(i * 4).getFloat(), s = lower.add(i * 4 + 12).getFloat();
                p0 = p0.plus(k0, p);
                p1 = p1.plus(k1, p);
                q0 = q0.plus(k0, q);
                q1 = q1.plus(k1, q);
                r0 = r0.plus(k0, r);
                r1 = r1.plus(k1, r);
                s0 = s0.plus(k0, s);
                s1 = s1.plus(k1, s);
            }
        }
        var least = V8.all(0f);
        p0.max(q0).max(r0.max(s0)).max(least).to(out);
        p1.max(q1).max(r1.max(s1)).max(least).to(out.add(outPlane));
    }
}
