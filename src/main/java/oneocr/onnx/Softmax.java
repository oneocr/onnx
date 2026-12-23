package oneocr.onnx;

import j2n.Address;

import static oneocr.onnx.Kernels.V;

/** Probabilities from the scores of the output layer, for {@link Kernels#soften}. */
final class Softmax {
    private Softmax() {}

    /** So far below the best score nothing counts: 32632 of them come to 0.0000002. */
    static final float NOTHING = -26f;

    /**
     * One step of a softmax, of which {@code top} is the greatest score: the sum of e^(score - top), and in
     * {@code found} how many scores are above {@code top + least} and then where they are. Blocks of 32 in
     * which all scores are negligible are passed over.
     */
    static float soften(Address p, int count, float top, float least, Address found) {
        var sum = V8.all(0f);
        var tops = V8.all(top);
        var n = 0;
        for (var i = 0; i < count; i += 32) {
            var left = count - i;
            var q = p.add((left >= 32 ? i : 0) * 4L);
            if (left < 32) {
                q = found.add((count + 1) * 4L);
                for (var k = 0; k < 32; k++) q.add(k * 4).putFloat(k < left ? p.add((i + k) * 4L).getFloat() : top + 4 * NOTHING);
            }
            V8 a = V8.at(q).minus(tops), b = V8.at(q.add(V)).minus(tops), c = V8.at(q.add(2 * V)).minus(tops), d = V8.at(q.add(3 * V)).minus(tops);
            var highest = a.max(b).max(c.max(d)).greatest();
            if (highest <= NOTHING) continue;
            sum = sum.plus(exp(a)).plus(exp(b)).plus(exp(c)).plus(exp(d));
            if (highest <= least) continue;
            for (var k = 0; k < 32 && k < left; k++)
                if (q.add(k * 4).getFloat() - top > least) found.add(++n * 4L).putInt(i + k);
        }
        found.putInt(n);
        return sum.sum();
    }

    /** e^x for x up to 0, taken as at least -26: a series for x / 64, squared six times. Right to about 1 in 500,000. */
    static V8 exp(V8 x) {
        var y = x.max(V8.all(NOTHING)).times(1 / 64f);
        var e = y.times(1 / 5040f).plus(V8.all(1 / 720f));
        e = y.times(e).plus(V8.all(1 / 120f));
        e = y.times(e).plus(V8.all(1 / 24f));
        e = y.times(e).plus(V8.all(1 / 6f));
        e = y.times(e).plus(V8.all(1 / 2f));
        e = y.times(e).plus(V8.all(1f));
        e = y.times(e).plus(V8.all(1f));
        for (var i = 0; i < 6; i++) e = e.times(e);
        return e;
    }
}
