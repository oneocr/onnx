package oneocr.onnx;

import java.nio.charset.StandardCharsets;
import java.util.*;

/** The 21 numbers about one word that the rejection network of OneOCR was trained on. */
final class WordFeatures {
    static final int COUNT = 21, LONGEST_LATIN = 30, BEAM = 20;
    static final String PUNCTUATION = ".*-=·・!…:。?_;、※¡~¿•<";

    record Word(float[] features, int length) {}

    /** The words of a line, or none when nothing was read. */
    static List<Word> of(Decoding line, int longest) {
        var words = new ArrayList<List<Decoding.Segment>>();
        for (var group : atSpaces(line.segments))
            for (var word : atPunctuationRuns(group, line.alphabet))
                for (var from = 0; from < word.size(); from += longest)
                    words.add(word.subList(from, Math.min(word.size(), from + longest)));
        var out = new ArrayList<Word>();
        var steps = line.lattice.size();
        for (var i = 0; i < words.size(); i++) {
            var word = words.get(i);
            var from = i == 0 ? 0 : (words.get(i - 1).getLast().end + word.getFirst().start) / 2 + 1;
            var to = i == words.size() - 1 ? steps - 1 : (word.getLast().end + words.get(i + 1).getFirst().start) / 2;
            var punctuated = word.size() > 1 && punctuation(word.get(0), line.alphabet) && punctuation(word.get(1), line.alphabet);
            out.add(new Word(features(line, word, from, to), punctuated ? 1 : word.size()));
        }
        return out;
    }

    private static boolean punctuation(Decoding.Segment s, Alphabet alphabet) {
        var c = alphabet.text()[s.id];
        return c.length() == 1 && PUNCTUATION.indexOf(c.charAt(0)) >= 0;
    }

    private static List<List<Decoding.Segment>> atSpaces(List<Decoding.Segment> segments) {
        var out = new ArrayList<List<Decoding.Segment>>();
        var current = new ArrayList<Decoding.Segment>();
        for (var s : segments) {
            if (s.id != TextRecognizer.SPACE_INDEX) {
                current.add(s);
                continue;
            }
            if (!current.isEmpty()) out.add(current);
            current = new ArrayList<>();
        }
        if (!current.isEmpty()) out.add(current);
        return out;
    }

    /** A run of two or more punctuation marks is a word of its own. */
    private static List<List<Decoding.Segment>> atPunctuationRuns(List<Decoding.Segment> group, Alphabet alphabet) {
        var out = new ArrayList<List<Decoding.Segment>>();
        var from = 0;
        var run = 0;
        for (var i = 0; i < group.size(); i++) {
            if (punctuation(group.get(i), alphabet)) {
                run++;
                if (run == 1 && i > 0 && i < group.size() - 1 && !punctuation(group.get(i - 1), alphabet)
                        && punctuation(group.get(i + 1), alphabet)) {
                    out.add(group.subList(from, i));
                    from = i;
                }
            } else {
                if (run > 1 && i > from) {
                    out.add(group.subList(from, i));
                    from = i;
                }
                run = 0;
            }
        }
        out.add(group.subList(from, group.size()));
        return out;
    }

    private static float[] features(Decoding line, List<Decoding.Segment> word, int from, int to) {
        var alphabet = line.alphabet;
        float n = word.size();
        var text = new StringBuilder();
        for (var s : word) text.append(alphabet.text()[s.id]);
        var readings = Readings.search(line, from, to, BEAM);

        var f = new float[COUNT];
        f[0] = (float) Math.log(n);
        f[1] = f[4] = -10;
        f[2] = 1;
        if (!readings.isEmpty()) {
            var first = readings.getFirst();
            var own = readings.getLast().score();
            for (var reading : readings)
                if (reading.text().contentEquals(text)) {
                    own = reading.score();
                    break;
                }
            f[1] = own / n;
            f[2] = -distance(first.text(), text.toString()) / n;
            f[4] = (own - first.score()) / n;
        }
        f[3] = -(distance(bestPath(word, alphabet), text.toString()) / n);

        var sum = 0.0;
        var notSpace = 0.0;
        var notBlank = 0.0;
        var notWordBreak = 0.0;
        var least = 1f;
        var mean = 0f;
        var histogram = new float[10];
        for (var s : word) {
            var p = s.own;
            var log = Math.log(p > 1e-9f ? p : 1e-9f);
            sum += log;
            notBlank += s.blank > 1e-9f ? Math.log(1 - s.blank) + log : log;
            notWordBreak += s.space > 1e-9f ? Math.log(1 - s.space) + log : log;
            notSpace += s.rival > 1e-9f ? Math.log(1 - s.rival) + log : log;
            var bin = 0;
            if (p >= 1e-6f) bin = Math.min(Math.max((int) (p / 0.1), 0), 9);
            else p = 1e-6f;
            least = Math.min(least, p);
            histogram[bin]++;
            mean += p / n;
        }
        f[5] = (float) sum / n;
        f[6] = (float) notSpace / n;
        f[7] = (float) notBlank / n;
        f[8] = (float) notWordBreak / n;
        f[9] = (float) Math.log(least);
        f[10] = (float) Math.log(mean);
        for (var i = 0; i < 10; i++) f[11 + i] = -(histogram[i] / n);
        return f;
    }

    /** What the word would spell if each character were the one with the highest mean at its steps. */
    private static String bestPath(List<Decoding.Segment> word, Alphabet alphabet) {
        var out = new StringBuilder();
        var previous = -1;
        Decoding.Segment before = null;
        for (var s : word) {
            var id = s.best;
            if (id >= 0) {
                if (id != alphabet.blank() && (previous < 0 || id != previous || before == null || s.start != before.end + 1))
                    out.append(before == null && id == TextRecognizer.SPACE_INDEX ? "" : alphabet.text()[id]);
                previous = id;
            }
            before = s;
        }
        return out.toString();
    }

    static float distance(String a, String b) {
        var x = a.getBytes(StandardCharsets.UTF_8);
        var y = b.getBytes(StandardCharsets.UTF_8);
        var row = new int[x.length + 1];
        for (var i = 0; i <= x.length; i++) row[i] = i;
        for (var j = 1; j <= y.length; j++) {
            var diagonal = row[0];
            row[0] = j;
            for (var i = 1; i <= x.length; i++) {
                var above = row[i];
                row[i] = Math.min(diagonal + (x[i - 1] == y[j - 1] ? 0 : 1), Math.min(row[i - 1], above) + 1);
                diagonal = above;
            }
        }
        return row[x.length];
    }
}
