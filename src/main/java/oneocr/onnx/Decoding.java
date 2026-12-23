package oneocr.onnx;

import java.util.*;

/**
 * A line decoded the way oneocr.dll looks at it when it judges it: the characters with the steps
 * they cover, and for each step the probabilities that alternatives are searched in.
 */
final class Decoding {
    static final float SURE_BLANK = (float) Math.log(0.99), PLAUSIBLE = (float) Math.log(0.05);

    /** One character: its index, the steps from first to last, and how the network weighed them. */
    static final class Segment {
        final int id, start;
        int end, best = -1;
        float own, blank, space, rival;

        Segment(int id, int start) {
            this.id = id;
            this.start = this.end = start;
        }
    }

    final Alphabet alphabet;
    final List<Segment> segments = new ArrayList<>();
    /** For each step, the characters an alternative reading may use there. */
    final List<TreeMap<Integer, Float>> lattice = new ArrayList<>();

    Decoding(Evidence evidence, Alphabet alphabet) {
        this.alphabet = alphabet;
        var n = evidence.steps.size();
        var columns = new ArrayList<TreeMap<Integer, Float>>(n);
        for (var step : evidence.steps) columns.add(column(step));
        var folded = new ArrayList<TreeMap<Integer, Float>>(n);
        var runStart = -1;
        var previous = alphabet.blank();
        var within = new int[n];
        for (var i = 0; i < n; i++) {
            var column = columns.get(i);
            var blank = column.getOrDefault(alphabet.blank(), -Float.MAX_VALUE);
            var merged = new TreeMap<Integer, Float>();
            folded.add(merged);
            within[i] = -1;
            if (blank > SURE_BLANK) {
                var held = false;
                if (runStart < 0) {
                    within[i] = -2;
                    if (previous == alphabet.blank() || column.getOrDefault(previous, -Float.MAX_VALUE) <= Evidence.LEAST) runStart = i;
                    else held = true;
                }
                if (!held) {
                    merged.put(alphabet.blank(), blank);
                    within[i] = i - runStart;
                    continue;
                }
            } else {
                runStart = -1;
            }
            previous = highest(column);
            for (var entry : column.entrySet())
                merged.merge(alphabet.folded()[entry.getKey()], entry.getValue(), Decoding::logAdd);
        }
        for (var i = 0; i < n; i++) {
            var o = within[i];
            var alternatives = new TreeMap<Integer, Float>();
            if (o == 0 || o == -2) alternatives.put(alphabet.blank(), 0f);
            else if (o < 0) folded.get(i).forEach((id, p) -> {
                if (p > PLAUSIBLE) alternatives.put(id, p);
            });
            lattice.add(alternatives);
            if (o > 0) columns.get(i).clear();
            else if (o == 0) columns.set(i, new TreeMap<>(Map.of(alphabet.blank(), 0f)));
        }
        characters(columns, within);
        for (var segment : segments) weigh(segment, folded);
    }

    private TreeMap<Integer, Float> column(Evidence.Step step) {
        var column = new TreeMap<Integer, Float>();
        for (var i = 0; i < step.ids().length; i++) column.put(step.ids()[i], step.logs()[i]);
        if (column.isEmpty()) column.put(alphabet.blank(), Evidence.LEAST);
        var trash = alphabet.trash() < 0 ? null : column.remove(alphabet.trash());
        if (trash != null && column.values().stream().noneMatch(v -> v > trash)) column.put(TextRecognizer.SPACE_INDEX, trash);
        return column;
    }

    private static int highest(TreeMap<Integer, Float> column) {
        var best = 0;
        var top = -Float.MAX_VALUE;
        for (var entry : column.entrySet())
            if (entry.getValue() > top) {
                top = entry.getValue();
                best = entry.getKey();
            }
        return best;
    }

    /** Greedy CTC, remembering how many steps each character was held for. */
    private void characters(List<TreeMap<Integer, Float>> columns, int[] within) {
        var previous = -1;
        Segment open = null;
        for (var i = 0; i < columns.size(); i++) {
            var column = columns.get(i);
            var empty = within[i] < 0 ? column.isEmpty() : within[i] > 0;
            var id = empty ? alphabet.blank() : highest(column);
            if (id != alphabet.blank() && id == previous) {
                if (open != null) open.end = i;
                continue;
            }
            previous = id;
            open = null;
            if (id == alphabet.blank()) continue;
            open = new Segment(id, i);
            segments.add(open);
        }
    }

    private void weigh(Segment segment, List<TreeMap<Integer, Float>> folded) {
        float n = segment.end - segment.start + 1;
        var mean = new HashMap<Integer, Float>();
        for (var i = segment.start; i <= segment.end; i++)
            folded.get(i).forEach((id, p) -> mean.merge(id, (float) Math.exp(p) / n, Float::sum));
        var own = alphabet.folded()[segment.id];
        segment.own = mean.getOrDefault(own, 0f);
        segment.blank = mean.getOrDefault(alphabet.blank(), 0f);
        segment.space = mean.getOrDefault(TextRecognizer.SPACE_INDEX, 0f);
        var top = 0f;
        for (var entry : mean.entrySet()) {
            if (entry.getValue() > top) {
                top = entry.getValue();
                segment.best = entry.getKey();
            }
            if (entry.getKey() != own) segment.rival = Math.max(segment.rival, entry.getValue());
        }
    }

    static float logAdd(float a, float b) {
        var high = Math.max(a, b);
        return (float) (high + Math.log1p(Math.exp(Math.min(a, b) - high)));
    }
}
