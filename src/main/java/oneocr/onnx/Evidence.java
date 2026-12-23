package oneocr.onnx;

import java.lang.foreign.MemorySegment;
import java.util.*;

import static java.lang.foreign.ValueLayout.*;

/** What the recognizer thought at each step of a line: every character it gave more than 1 in 10,000, with the logarithm of its probability. */
final class Evidence {
    static final float LEAST = -9.2103405f;

    /** The characters of one step, by rising index. */
    record Step(int[] ids, float[] logs) {}

    final List<Step> steps = new ArrayList<>();

    /** Scores this far below the best add under 4 in 1000 to the sum even if all 32632 characters of CJK had them. */
    static final float NEGLIGIBLE = 16;
    /** So many scores are looked at together, as nearly all are far below the best. */
    static final int BLOCK = 64;

    private float[] row = new float[0];

    /** One step from its scores before (or after) the softmax; {@code best} is the highest of them. */
    void add(MemorySegment scores, int count, int best) {
        if (row.length < count) row = new float[count];
        MemorySegment.copy(scores, JAVA_FLOAT, 0, row, 0, count);
        var top = row[best];
        var sum = 0.0;
        var ids = new int[8];
        var found = 0;
        for (var from = 0; from < count; from += BLOCK) {
            var to = Math.min(from + BLOCK, count);
            if (highest(row, from, to) <= top - NEGLIGIBLE) continue;
            for (var i = from; i < to; i++) {
                var below = row[i] - top;
                if (below <= -NEGLIGIBLE) continue;
                sum += Math.exp(below);
                if (below <= LEAST) continue;
                if (found == ids.length) ids = Arrays.copyOf(ids, found * 2);
                ids[found++] = i;
            }
        }
        keep(ids, found, i -> row[i] - top, Math.log(sum));
    }

    /** The same with what {@link Softmax#soften} found: the characters above {@link #LEAST} against the best, and the sum over all. */
    void add(MemorySegment scores, MemorySegment found, float top, double sum) {
        var ids = found.asSlice(Integer.BYTES, found.get(JAVA_INT, 0) * (long) Integer.BYTES).toArray(JAVA_INT);
        keep(ids, ids.length, i -> scores.getAtIndex(JAVA_FLOAT, i) - top, Math.log(sum));
    }

    private static float highest(float[] values, int from, int to) {
        var highest = Float.NEGATIVE_INFINITY;
        for (var i = from; i < to; i++) highest = Math.max(highest, values[i]);
        return highest;
    }

    /** The same from an array that already holds logarithms of probabilities. */
    void add(float[] data, int base, int count) {
        var ids = new int[8];
        var found = 0;
        for (var i = 0; i < count; i++) {
            if (data[base + i] <= LEAST) continue;
            if (found == ids.length) ids = Arrays.copyOf(ids, found * 2);
            ids[found++] = i;
        }
        keep(ids, found, i -> data[base + i], 0);
    }

    private interface Score {
        float of(int id);
    }

    private void keep(int[] ids, int found, Score score, double log) {
        var kept = new int[found];
        var logs = new float[found];
        var n = 0;
        for (var i = 0; i < found; i++) {
            var p = (float) (score.of(ids[i]) - log);
            if (p <= LEAST) continue;
            kept[n] = ids[i];
            logs[n++] = p;
        }
        steps.add(new Step(Arrays.copyOf(kept, n), Arrays.copyOf(logs, n)));
    }
}
