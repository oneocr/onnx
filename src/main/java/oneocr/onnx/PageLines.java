package oneocr.onnx;

import ai.onnxruntime.OrtException;

import java.io.IOException;
import java.util.*;
import java.util.stream.IntStream;

/**
 * The lines of a page in reading order, and which way up the page is, from one run of the detector.
 *
 * <p>The detector finds text that runs downwards as well as text that runs across, so a page on its
 * side needs no second look. What it cannot tell is up from down; the script classifier can, and the
 * longest lines are asked. This is how oneocr.dll does it.
 */
final class PageLines {
    /** Lines that are asked which way up they are. */
    static final int ASKED = 8;

    final List<List<LineShape>> rows;
    /** The lines of all rows, one after the other. */
    final List<LineShape> shapes;
    /** Which way most of the page's text runs, as the page lies there. */
    final boolean vertical;
    final int angle;
    /** Vertical writing on an upright page, as opposed to a page that lies on its side. */
    final boolean verticalWriting;
    /** What the classifier said of the lines that were asked. */
    final Map<LineBox, ScriptVerdict> verdicts;

    private PageLines(boolean vertical, List<List<LineShape>> rows, int angle, boolean verticalWriting, Map<LineBox, ScriptVerdict> verdicts) {
        this.vertical = vertical;
        this.rows = rows;
        this.shapes = rows.stream().flatMap(List::stream).toList();
        this.angle = angle;
        this.verticalWriting = verticalWriting;
        this.verdicts = verdicts;
    }

    /** The lines of a page whose angle is known and that was turned upright. */
    static PageLines upright(List<LineShape> shapes, int angle, boolean vertical) {
        return new PageLines(vertical, rows(shapes, vertical), angle, vertical, new IdentityHashMap<>());
    }

    /** The lines of a page as it lies there. */
    static PageLines find(Raster page, List<LineShape> shapes, boolean vertical, ScriptClassifier classifier, TextRecognizer recognizer) throws OrtException, IOException {
        var asked = asked(shapes, vertical);
        var answers = Workers.map(asked.size(), i -> {
            var picture = picture(page, shapes.get(asked.get(i)));
            var verdict = classifier.classify(picture);
            Pictures.giveBack(picture);
            return verdict;
        });

        double upright = 0, cjk = 0;
        var known = new IdentityHashMap<LineBox, ScriptVerdict>();
        for (var i = 0; i < answers.length; i++) {
            var verdict = (ScriptVerdict) answers[i];
            upright += verdict.flipScore();
            if (verdict.scriptIndex() == ScriptGroup.CJK.classifierIndex()) cjk++;
            known.put(shapes.get(asked.get(i)).box(), verdict);
        }
        var flipped = upright < 0;
        var writing = vertical && !flipped && cjk > answers.length / 2.0 && VerticalWriting.on(page, asked.stream().map(shapes::get).toList(), recognizer);
        var turned = flipped ? shapes.stream().map(s -> s.vertical() == vertical ? s.flip() : s).toList() : shapes;
        // what was said of a line the wrong way up is worth nothing for its script
        if (flipped) known.clear();
        return new PageLines(vertical, rows(turned, vertical), (vertical && !writing ? 90 : 0) + (flipped ? 180 : 0), writing, known);
    }

    /** The longest of the page's own lines. */
    static List<Integer> asked(List<LineShape> shapes, boolean vertical) {
        return IntStream.range(0, shapes.size()).filter(i -> shapes.get(i).vertical() == vertical).boxed()
                .sorted(Comparator.comparingDouble(i -> -shapes.get(i).length())).limit(ASKED).toList();
    }

    /** The lines of a page with lines that run across, known to be upside down. */
    static PageLines upsideDown(List<LineShape> shapes) {
        return new PageLines(false, rows(shapes.stream().map(s -> s.vertical() ? s : s.flip()).toList(), false), 180, false, new IdentityHashMap<>());
    }

    /** The page's own lines first, then those that run across them. */
    static List<List<LineShape>> rows(List<LineShape> shapes, boolean vertical) {
        var rows = Rows.of(shapes.stream().filter(s -> s.vertical() == vertical).toList());
        rows.addAll(Rows.of(shapes.stream().filter(s -> s.vertical() != vertical).toList()));
        return rows;
    }

    /** Whether this line runs across the others, and so has to be asked by itself which way up it is. */
    boolean aside(LineShape line) {
        return line.vertical() != vertical;
    }

    /**
     * How far the page is turned, as oneocr.dll gives it: the quarter turns and the slope of the lines
     * together, in degrees from 0 to 360.
     */
    double turn() {
        var own = shapes.stream().filter(s -> !aside(s)).sorted(Comparator.comparingDouble(LineShape::slope)).toList();
        var half = own.stream().mapToDouble(LineShape::length).sum() / 2;
        var slope = 0.0;
        for (var line : own) {
            slope = Math.toDegrees(line.slope());
            half -= line.length();
            if (half <= 0) break;
        }
        return Math.round((angle + slope + 360) * 100) / 100.0 % 360;
    }

    /** The lines that were read, in order: column by column, and rows of a right-to-left script from the right to the left. */
    List<OcrLine> inOrder(Object[] read) {
        var own = new ArrayList<List<Columns.Piece<OcrLine>>>();
        var across = new ArrayList<List<Columns.Piece<OcrLine>>>();
        var at = 0;
        for (var row : rows) {
            var lines = new ArrayList<Columns.Piece<OcrLine>>();
            for (var i = 0; i < row.size(); i++) if (read[at + i] != null) lines.add(Rows.piece(row.get(i), (OcrLine) read[at + i]));
            at += row.size();
            if (!lines.isEmpty()) (aside(row.getFirst()) ? across : own).add(lines);
        }
        var ordered = Columns.order(own, leftwards(own.stream().flatMap(List::stream).toList()));
        ordered.addAll(across);
        var out = new ArrayList<OcrLine>(read.length);
        for (var row : ordered) (row.size() > 1 && leftwards(row) ? row.reversed() : row).forEach(p -> out.add(p.line()));
        return out;
    }

    private static boolean leftwards(List<Columns.Piece<OcrLine>> lines) {
        return lines.stream().filter(p -> ScriptGroup.leftwards(p.line().getScript())).count() * 2 > lines.size();
    }

    /** The line as the classifier and the recognizers want it: level, sixty high, its width a multiple of four. */
    static Raster picture(Raster page, LineShape line) {
        var width = (int) Math.ceil(TextRecognizer.HEIGHT * line.length() / line.thickness() / 4) * 4;
        return page.line(line, Math.max(TextRecognizer.MIN_WIDTH, width), TextRecognizer.HEIGHT);
    }
}
