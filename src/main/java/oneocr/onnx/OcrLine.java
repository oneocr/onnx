package oneocr.onnx;

import datapotter.datahelper.Data;

import java.util.List;

@Data
public final class OcrLine extends OcrLine_A {
    String text;
    Quad bounds;
    Boolean vertical;
    String script;
    /** What OneOCR's own network says the line deserves to be believed, 0 to 1; not a number where it was not asked. */
    double belief = Double.NaN;
    List<OcrWord> words = List.of();
}
