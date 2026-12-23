package oneocr.onnx;

import java.util.*;

/**
 * One line for each line of text. The detector's three levels may find the same line, and in small print
 * one level finds it together with pieces of it.
 */
public final class LevelMerge {
    /** Shared part of the smaller one above which two outlines in one row are the same text, and above which they are so in any case. */
    static final double SAME_ROW = 0.3, SAME = 0.7;
    /** An outline shorter than this many times its height is about square, and its direction is a guess: against the page's own it counts by this part. */
    static final double SQUARE = 1.6, DOUBTED = 0.5;

    private LevelMerge() {}

    public static List<LineShape> merge(List<List<LineShape>> perLevel) {
        return merge(perLevel, null);
    }

    /** {@code vertical} is the direction of most of the page's text, or null. A word such as "a" is found in both directions, and turned on its side it would be misread. */
    static List<LineShape> merge(List<List<LineShape>> perLevel, Boolean vertical) {
        var all = new ArrayList<LineShape>();
        perLevel.forEach(all::addAll);
        // the longer first, as the pieces of a line may well have the better score; of two as long, the surer
        // one, which is the tighter one as well. The height does not count: a level too coarse for the print
        // gives tall outlines
        all.sort(Comparator.comparingDouble((LineShape s) -> s.score() * s.score() * s.length() * (doubted(s, vertical) ? DOUBTED : 1)).reversed());

        var kept = new ArrayList<LineShape>();
        for (var candidate : all)
            if (kept.stream().map(k -> k.beside(candidate)).noneMatch(k -> containment(candidate, k) > (sameRow(k, candidate) ? SAME_ROW : SAME))) kept.add(candidate);
        return kept;
    }

    private static boolean doubted(LineShape s, Boolean vertical) {
        return vertical != null && s.vertical() != vertical && s.length() < SQUARE * s.thickness();
    }

    /** Whether the middle of {@code piece} lies in the middle half of {@code line}, or the two run in different directions. */
    static boolean sameRow(LineShape line, LineShape piece) {
        if (line.vertical() != piece.vertical()) return true;
        double[] a = middle(line), b = middle(piece);
        double cos = Math.cos(line.slope()), sin = Math.sin(line.slope()), x = b[0] - a[0], y = b[1] - a[1];
        var away = Math.abs(line.vertical() ? x * cos + y * sin : y * cos - x * sin);
        return away < Math.min(line.thickness(), piece.thickness()) / 2;
    }

    static double[] middle(LineShape s) {
        var c = s.corners();
        return new double[]{(c[0] + c[2] + c[4] + c[6]) / 4, (c[1] + c[3] + c[5] + c[7]) / 4};
    }

    /** How much of the smaller of two lines lies inside the other. */
    static double containment(LineShape a, LineShape b) {
        LineBox p = a.crop(), q = b.crop();
        if (p.right() <= q.x() || q.right() <= p.x() || p.bottom() <= q.y() || q.bottom() <= p.y()) return 0;
        var smaller = Math.min(a.area(), b.area());
        return smaller <= 0 ? 0 : a.shared(b) / smaller;
    }
}
