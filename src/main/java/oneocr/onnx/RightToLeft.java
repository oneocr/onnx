package oneocr.onnx;

import java.util.*;

import static java.lang.Character.*;

/**
 * Hebrew and Arabic lines, from the order in which their signs stand in the picture to the order in
 * which they are read and stored. The recognizer goes through a picture from left to right, so what it
 * finds is the line backwards, except for the numbers and the words of other scripts in it, which run
 * to the right there as well.
 */
final class RightToLeft {
    static final String OPENING = "([{<«﴾", CLOSING = ")]}>»﴿";

    private RightToLeft() {}

    /** The signs as they are read. A line without a right-to-left letter stays as it is. */
    static List<CharRun> read(List<CharRun> seen) {
        if (seen.stream().noneMatch(r -> letter(r) < 0)) return seen;
        var out = new ArrayList<>(seen.reversed());
        for (var i = 0; i < out.size(); ) {
            var end = forward(out, i);
            if (end > i) Collections.reverse(out.subList(i, end));
            else out.set(end++, mirrored(out.get(i)));
            i = end;
        }
        return out;
    }

    /** Where the stretch that runs to the right ends, if one begins at {@code i}: words and numbers with what stands between them. */
    static int forward(List<CharRun> line, int i) {
        var kind = letter(line.get(i));
        if (kind <= 0) return i;
        var end = i + 1;
        var words = kind == WORD;
        for (var k = end; k < line.size(); k++) {
            var next = letter(line.get(k));
            if (next < 0) break;
            if (next == 0) {
                // a space ends a number, and only a word on both sides carries over other signs
                if (!words && !".,:/-٫٬%".contains(line.get(k).text())) break;
                continue;
            }
            if (next == WORD && !words) break;
            if (!words && k > end + 1) break;
            end = k + 1;
        }
        return end;
    }

    static final int WORD = 2, DIGIT = 1;

    /** Below zero for a letter that is written to the left, {@link #WORD} for one written to the right, {@link #DIGIT} for a digit, zero for the rest. */
    static int letter(CharRun run) {
        if (run.text().isEmpty()) return 0;
        return switch (getDirectionality(run.text().codePointAt(0))) {
            case DIRECTIONALITY_RIGHT_TO_LEFT, DIRECTIONALITY_RIGHT_TO_LEFT_ARABIC -> -1;
            case DIRECTIONALITY_LEFT_TO_RIGHT -> WORD;
            case DIRECTIONALITY_EUROPEAN_NUMBER, DIRECTIONALITY_ARABIC_NUMBER -> isDigit(run.text().codePointAt(0)) ? DIGIT : 0;
            default -> 0;
        };
    }

    /** An opening bracket looks like a closing one when the line runs to the left. */
    static CharRun mirrored(CharRun run) {
        int open = run.text().length() == 1 ? OPENING.indexOf(run.text()) : -1, close = run.text().length() == 1 ? CLOSING.indexOf(run.text()) : -1;
        if (open < 0 && close < 0) return run;
        return new CharRun(String.valueOf(open >= 0 ? CLOSING.charAt(open) : OPENING.charAt(close)), run.probability(), run.step());
    }
}
