package oneocr.onnx;

import java.util.*;
import java.util.function.ToDoubleFunction;

import static java.lang.Math.*;

/**
 * From the cells that make up a line to its outline, which may slope as the paper did under the camera.
 *
 * <p>Every cell brings an outline of its own for the text around it. The line's upper and lower edge are
 * the mean of theirs, its ends the mean of the last few on either side. That is what oneocr.dll does,
 * found by comparing its outlines with these cells. The outermost edges instead of the mean gave
 * pictures 1.4 times too tall, with the letters small in them, and cost a third of the words of a scan.
 */
public final class LineShapes {
    /** How many times its height a line must be long for the centres of its cells to give its direction. */
    static final double LONG = 3, STEEPEST = toRadians(40);

    /** Columns of cells at each end that say where the line ends. */
    static final int ENDS = 3;

    private LineShapes() {}

    static LineShape build(List<Integer> cells, DetectionMaps maps, boolean vertical) {
        var anchor = maps.anchor();
        var cols = maps.cols;
        var quads = new ArrayList<double[]>(cells.size());
        var score = 0.0;
        cells.sort(Comparator.comparingInt(i -> vertical ? i / cols : i % cols));
        for (var index : cells) {
            var r = index / cols;
            var c = index % cols;
            var quad = new double[DetectionMaps.DELTA_CHANNELS];
            for (var k = 0; k < DetectionMaps.CORNERS; k++) {
                quad[k * 2] = (maps.centreX(c) + maps.delta(vertical, k * 2, r, c) * anchor) / maps.scaleX;
                quad[k * 2 + 1] = (maps.centreY(r) + maps.delta(vertical, k * 2 + 1, r, c) * anchor) / maps.scaleY;
            }
            quads.add(quad);
            score += maps.score(vertical, r, c);
        }
        int first = place(cells.getFirst(), cols, vertical), last = place(cells.getLast(), cols, vertical);
        var from = quads.subList(0, (int) cells.stream().filter(i -> place(i, cols, vertical) < first + ENDS).count());
        var to = quads.subList((int) cells.stream().filter(i -> place(i, cols, vertical) <= last - ENDS).count(), quads.size());

        var slope = slope(quads, vertical);
        double cos = cos(slope), sin = sin(slope);
        // the two corners of each edge, as places in x, y, x, y, ... clockwise from the top left
        var left = mean(vertical ? quads : from, q -> across(q, 0, cos, sin) + across(q, 6, cos, sin));
        var right = mean(vertical ? quads : to, q -> across(q, 2, cos, sin) + across(q, 4, cos, sin));
        var top = mean(vertical ? from : quads, q -> down(q, 0, cos, sin) + down(q, 2, cos, sin));
        var bottom = mean(vertical ? to : quads, q -> down(q, 4, cos, sin) + down(q, 6, cos, sin));
        if (right - left < LineSegmenter.MIN_SIDE || bottom - top < LineSegmenter.MIN_SIDE) return null;
        return new LineShape(new LineBox(left, top, right - left, bottom - top), slope, score / cells.size(), vertical, false);
    }

    static int place(int cell, int cols, boolean vertical) {
        return vertical ? cell / cols : cell % cols;
    }

    static double across(double[] q, int k, double cos, double sin) {
        return q[k] * cos + q[k + 1] * sin;
    }

    static double down(double[] q, int k, double cos, double sin) {
        return q[k + 1] * cos - q[k] * sin;
    }

    static double mean(List<double[]> quads, ToDoubleFunction<double[]> twoCorners) {
        return quads.stream().mapToDouble(twoCorners).average().orElse(0) / 2;
    }

    /**
     * The angle by which the line departs from level (or a vertical one from upright), in radians. On a
     * long line the centres of the cells' outlines tell the direction best, on a short one their edges do.
     */
    static double slope(List<double[]> quads, boolean vertical) {
        int a = vertical ? 1 : 0, b = 1 - a, near = vertical ? 6 : 2, other = vertical ? 2 : 6;
        double along = 0, across = 0, thick = 0, ma = 0, mb = 0;
        for (var q : quads) {
            along += q[near + a] - q[a] + q[4 + a] - q[other + a];
            across += q[near + b] - q[b] + q[4 + b] - q[other + b];
            thick += abs(q[other + b] - q[b]) / quads.size();
            ma += centre(q, a) / quads.size();
            mb += centre(q, b) / quads.size();
        }
        double saa = 0, sab = 0, low = Double.MAX_VALUE, high = -Double.MAX_VALUE;
        for (var q : quads) {
            double u = centre(q, a), v = centre(q, b);
            saa += (u - ma) * (u - ma);
            sab += (u - ma) * (v - mb);
            low = min(low, u);
            high = max(high, u);
        }
        var angle = high - low > LONG * thick ? atan2(sab, saa) : atan2(across, along);
        if (abs(angle) > STEEPEST) return 0;
        return vertical ? -angle : angle;
    }

    static double centre(double[] q, int axis) {
        return (q[axis] + q[2 + axis] + q[4 + axis] + q[6 + axis]) / 4;
    }
}
