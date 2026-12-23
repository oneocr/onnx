package oneocr.onnx;

import java.util.List;

/** {@code belief} is what {@link DoubtFilter} says of the line, and not a number where it was not asked. */
record RecognizedLine(List<List<CharRun>> words, int steps, double belief) {}
