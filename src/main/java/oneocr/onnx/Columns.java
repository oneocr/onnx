package oneocr.onnx;

import java.util.*;

/**
 * Running text set in columns: each column is read to its end before the next one. {@link Rows} alone
 * would read across them.
 *
 * <p>Tables and forms also have gaps that run down the page, and there the rows are what belongs together.
 * So a gap divides columns only if it passes at least {@link #LINES} lines on either side, and if on both
 * sides most lines are nearly as wide as the column and hold a good many characters.
 */
final class Columns {
    static final int LINES = 4;
    /** A gap is at least this wide, and a column at least so wide, in heights of a line. */
    static final double GAP = 0.6, COLUMN = 12;
    /** A line is full from this part of the column's width, and this part of the lines has to be full. */
    static final double FULL = 0.75, MOST = 0.6;

    /** A line as the reader sees it, from {@code along} to {@code end}. */
    record Piece<T>(T line, double along, double end, double height) {}

    private record Gap(double from, double to) {
        Gap and(Gap o) {
            return new Gap(Math.max(from, o.from), Math.min(to, o.to));
        }

        double width() {
            return to - from;
        }
    }

    private Columns() {}

    /** The rows in reading order; {@code leftwards} if the right column comes first. */
    static <T> List<List<Piece<T>>> order(List<List<Piece<T>>> rows, boolean leftwards) {
        var out = new ArrayList<List<Piece<T>>>();
        for (var at = 0; at < rows.size(); ) {
            var best = (Gap) null;
            var until = at;
            for (var gap : gaps(rows.subList(at, Math.min(at + LINES, rows.size())))) {
                var narrowed = gap;
                var end = at;
                for (; end < rows.size(); end++) {
                    var next = narrow(narrowed, rows.get(end));
                    if (next == null) break;
                    narrowed = next;
                }
                if (end > until && divides(rows.subList(at, end), narrowed)) {
                    best = narrowed;
                    until = end;
                }
            }
            if (best == null) out.add(rows.get(at++));
            else {
                List<List<Piece<T>>> left = order(side(rows.subList(at, until), best, true), leftwards), right = order(side(rows.subList(at, until), best, false), leftwards);
                out.addAll(leftwards ? right : left);
                out.addAll(leftwards ? left : right);
                at = until;
            }
        }
        return out;
    }

    /** Where a column could end: between two pieces of one of these rows. The first of them may be one piece only. */
    private static <T> List<Gap> gaps(List<List<Piece<T>>> rows) {
        var out = new ArrayList<Gap>();
        for (var row : rows) for (var i = 1; i < row.size(); i++) out.add(new Gap(row.get(i - 1).end, row.get(i).along));
        return out;
    }

    /** The gaps of a row, with what lies before and after it. */
    private static <T> List<Gap> free(List<Piece<T>> row) {
        var out = gaps(List.of(row));
        out.add(new Gap(Double.NEGATIVE_INFINITY, row.getFirst().along));
        out.add(new Gap(row.getLast().end, Double.POSITIVE_INFINITY));
        return out;
    }

    /** What is left of the gap after this row, the widest part if there are several, or null if the row closes it. */
    private static <T> Gap narrow(Gap gap, List<Piece<T>> row) {
        var height = row.stream().mapToDouble(Piece::height).max().orElse(0);
        return free(row).stream().map(gap::and).filter(g -> g.width() >= GAP * height).max(Comparator.comparingDouble(Gap::width)).orElse(null);
    }

    private static <T> boolean divides(List<List<Piece<T>>> rows, Gap gap) {
        return text(side(rows, gap, true)) && text(side(rows, gap, false));
    }

    /** Whether these are the lines of a column of running text. */
    private static <T> boolean text(List<List<Piece<T>>> rows) {
        if (rows.size() < LINES) return false;
        var from = rows.stream().mapToDouble(r -> r.getFirst().along).min().orElse(0);
        var width = rows.stream().mapToDouble(r -> r.getLast().end).max().orElse(0) - from;
        var heights = rows.stream().mapToDouble(r -> r.getFirst().height).sorted().toArray();
        var full = rows.stream().filter(r -> r.stream().mapToDouble(p -> p.end - p.along).sum() >= FULL * width).count();
        return width >= COLUMN * heights[heights.length / 2] && full >= MOST * rows.size();
    }

    private static <T> List<List<Piece<T>>> side(List<List<Piece<T>>> rows, Gap gap, boolean left) {
        var middle = (gap.from + gap.to) / 2;
        return rows.stream().map(r -> r.stream().filter(p -> (p.along + p.end) / 2 < middle == left).toList()).filter(r -> !r.isEmpty()).toList();
    }
}
