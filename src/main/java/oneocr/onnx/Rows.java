package oneocr.onnx;

import java.util.*;

/**
 * Puts lines into the order in which they are read: from the top down, and pieces that stand beside each
 * other from the left to the right. The detector cuts a line at wide gaps, and on a page that slopes or
 * was typed unevenly the right piece may lie a little higher than the left one.
 */
final class Rows {
    /** Two pieces are beside each other when their middles differ by less than this part of the lower one's height. */
    static final double BESIDE = 0.5;

    /** A line seen as the reader does, whichever way the page lies: along and down from the top left. */
    private record Seen(LineShape shape, double along, double end, double middle, double top, double lean) {}

    private Rows() {}

    static List<List<LineShape>> of(List<LineShape> shapes) {
        var open = new ArrayList<>(shapes.stream().map(Rows::seen).sorted(Comparator.comparingDouble(Seen::top)).toList());
        var rows = new ArrayList<List<LineShape>>();
        while (!open.isEmpty()) {
            var row = new ArrayList<>(List.of(open.removeFirst()));
            for (var i = open.iterator(); i.hasNext(); ) {
                var next = i.next();
                if (row.stream().anyMatch(s -> beside(s, next)) && row.stream().noneMatch(s -> overlap(s, next))) {
                    row.add(next);
                    i.remove();
                }
            }
            row.sort(Comparator.comparingDouble(Seen::along));
            rows.add(row.stream().map(Seen::shape).toList());
        }
        return rows;
    }

    /** The line with its place in reading direction, for {@link Columns}. */
    static <T> Columns.Piece<T> piece(LineShape shape, T line) {
        var seen = seen(shape);
        return new Columns.Piece<>(line, seen.along, seen.end, shape.thickness());
    }

    static boolean beside(Seen a, Seen b) {
        var expected = a.middle + Math.tan(a.lean) * (b.along - a.along);
        return Math.abs(b.middle - expected) < BESIDE * Math.min(a.shape.thickness(), b.shape.thickness());
    }

    static boolean overlap(Seen a, Seen b) {
        return Math.min(a.end, b.end) - Math.max(a.along, b.along) > BESIDE * Math.min(a.shape.thickness(), b.shape.thickness());
    }

    private static Seen seen(LineShape shape) {
        var c = shape.stretch(0, 1, false);
        double[] first = turn(shape, c[0], c[1]), last = turn(shape, c[2], c[3]), below = turn(shape, c[6], c[7]);
        return new Seen(shape, first[0], last[0], (first[1] + below[1]) / 2, first[1], shape.slope());
    }

    /** A place on the page in the reader's own along and down. */
    private static double[] turn(LineShape shape, double x, double y) {
        double along = shape.vertical() ? y : x, down = shape.vertical() ? -x : y;
        return shape.flipped() ? new double[]{-along, -down} : new double[]{along, down};
    }
}
