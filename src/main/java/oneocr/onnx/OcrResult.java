package oneocr.onnx;

import datapotter.datahelper.Data;

import java.util.List;
import java.util.stream.Collectors;

@Data
public final class OcrResult extends OcrResult_A {
    List<OcrLine> lines = List.of();
    /** Lines that were read and are not believed, or gave no text at all, in no order; their text is not part of the result. */
    List<OcrLine> rejected = List.of();
    /** How the page has to be turned to stand upright, in quarter turns: 0, 90, 180 or 270. */
    Integer imageAngle = 0;
    /** The same with the slope of the lines, in degrees from 0 to 360. */
    Double textAngle = 0.0;

    public String fullText() {
        return lines.stream().map(OcrLine::getText).collect(Collectors.joining("\n"));
    }
}
