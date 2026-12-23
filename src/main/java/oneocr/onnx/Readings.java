package oneocr.onnx;

import java.util.*;

/** The most probable spellings of a stretch of steps, by a beam search that adds up the paths spelling the same. */
final class Readings {
    record Reading(String text, float score) {}

    private record Path(int id, float score, Path before) {}

    static List<Reading> search(Decoding line, int from, int to, int beam) {
        var lattice = line.lattice;
        while (from < to && lattice.get(from).isEmpty()) from++;
        while (to > from && lattice.get(to).isEmpty()) to--;
        if (from > to || lattice.get(from).isEmpty()) return List.of();
        var paths = new ArrayList<Path>();
        lattice.get(from).forEach((id, p) -> paths.add(new Path(id, p, null)));
        var best = best(paths, beam);
        for (var step = from + 1; step <= to; step++) {
            var column = lattice.get(step);
            if (column.isEmpty()) continue;
            var next = new ArrayList<Path>(best.size() * column.size());
            for (var entry : column.entrySet())
                for (var path : best) next.add(new Path(entry.getKey(), entry.getValue() + path.score, path));
            best = best(next, beam);
        }
        var spellings = new HashMap<String, Float>();
        for (var path : best) {
            var text = spell(path, line.alphabet);
            if (!text.isEmpty()) spellings.merge(text, path.score, Decoding::logAdd);
        }
        var out = new ArrayList<Reading>();
        spellings.forEach((text, score) -> out.add(new Reading(text, score)));
        out.sort((a, b) -> Float.compare(b.score, a.score));
        return out;
    }

    private static List<Path> best(List<Path> paths, int beam) {
        paths.sort((a, b) -> Float.compare(b.score, a.score));
        return paths.size() > beam ? paths.subList(0, beam) : paths;
    }

    private static String spell(Path last, Alphabet alphabet) {
        var ids = new ArrayList<Integer>();
        for (var node = last; node != null; node = node.before)
            if (node.id != alphabet.blank() && (node.before == null || node.id != node.before.id)) ids.add(node.id);
        var out = new StringBuilder();
        for (var i = ids.size() - 1; i >= 0; i--) out.append(alphabet.text()[ids.get(i)]);
        return out.toString().strip();
    }
}
