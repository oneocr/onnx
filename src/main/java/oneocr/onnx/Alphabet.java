package oneocr.onnx;

/**
 * The recognizer's characters as the doubt filter sees them: a capital counts as its small letter,
 * and one index may stand for "nothing that can be written", which counts as a space.
 */
record Alphabet(String[] text, int[] folded, int blank, int trash) {
    static Alphabet of(Vocabulary vocabulary, ScriptGroup script) {
        var n = script.vocabSize;
        var index = new java.util.HashMap<String, Integer>();
        for (var i = 0; i < n; i++) index.putIfAbsent(vocabulary.charAt(i), i);
        var text = new String[n];
        var folded = new int[n];
        for (var i = 0; i < n; i++) {
            var c = i == TextRecognizer.SPACE_INDEX ? " " : vocabulary.charAt(i);
            var small = c.toLowerCase(java.util.Locale.ROOT);
            var at = small.equals(c) ? null : index.get(small);
            folded[i] = at == null ? i : at;
            text[i] = at == null ? c : small;
        }
        return new Alphabet(text, folded, script.blankIndex(), script == ScriptGroup.LATIN ? n - 2 : -1);
    }
}
