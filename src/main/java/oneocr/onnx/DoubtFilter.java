package oneocr.onnx;

import java.io.IOException;
import java.nio.file.Files;
import java.util.Optional;

/**
 * Says how much a line deserves to be believed, as oneocr.dll does: every word is described by
 * {@link WordFeatures}, a small network of OneOCR's scores it, and the line gets the mean of its
 * words by their lengths. A line below the limit of its script is what the network takes for a
 * stain, a stamp or a picture read as letters.
 */
final class DoubtFilter {
    final SmallNet net;
    final Alphabet alphabet;
    final ScriptGroup script;

    private DoubtFilter(SmallNet net, Alphabet alphabet, ScriptGroup script) {
        this.net = net;
        this.alphabet = alphabet;
        this.script = script;
    }

    /** Empty where the model folder has no rejection network for the script, as after modelex up to 2.1. */
    static Optional<DoubtFilter> open(ModelPaths paths, Vocabulary vocabulary, ScriptGroup script) throws IOException {
        var file = paths.rejection(script);
        return Files.exists(file) ? Optional.of(new DoubtFilter(new SmallNet(new OnnxFile(file)), Alphabet.of(vocabulary, script), script)) : Optional.empty();
    }

    /** The limits oneocr.dll's settings give for each script. */
    static double limit(ScriptGroup script) {
        return switch (script) {
            case LATIN -> 0.2971;
            case CJK -> 0.2985;
            case CYRILLIC -> 0.2099;
            case ARABIC -> 0.2983;
            case DEVANAGARI -> 0.2291;
            case GREEK -> 0.317;
            case THAI -> 0.3306;
            case HEBREW -> 0.0718;
            case TAMIL -> 0.0444;
        };
    }

    /** Between 0 and 1; 0 for a line with no words. */
    double belief(Evidence evidence) {
        var words = WordFeatures.of(new Decoding(evidence, alphabet),
                script == ScriptGroup.LATIN ? WordFeatures.LONGEST_LATIN : Integer.MAX_VALUE / 2);
        double total = 0, weight = 0;
        for (var word : words) {
            total += word.length() * net.yes(word.features());
            weight += word.length();
        }
        return weight == 0 ? 0 : total / weight;
    }
}
