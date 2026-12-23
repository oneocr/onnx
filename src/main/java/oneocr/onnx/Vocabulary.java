package oneocr.onnx;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.Arrays;

public final class Vocabulary {
    final String[] entries;

    Vocabulary(String[] entries) {
        this.entries = entries;
    }

    public int size() {
        return entries.length;
    }

    public String charAt(int index) {
        return index >= 0 && index < entries.length && entries[index] != null ? entries[index] : "";
    }

    public static Vocabulary load(Path file, int vocabSize) throws IOException {
        var entries = new String[vocabSize];
        for (var line : Files.readAllLines(file, StandardCharsets.UTF_8)) {
            if (line.isEmpty()) continue;
            var colon = line.indexOf(':');
            if (colon <= 0) continue;
            var index = parse(line.substring(0, colon));
            if (index < 0 || index >= vocabSize) continue;
            var value = line.substring(colon + 1);
            entries[index] = value.startsWith(" ") ? value.substring(1) : value;
        }
        if (backwards(entries))
            System.err.println(file.getFileName() + " lists its letters backwards and gives wrong text. It was made by an early version of"
                    + " oneocr-modelex; make it again with the present one.");
        return new Vocabulary(entries);
    }

    /** Early versions of modelex took down right-to-left letters in the order the DLL returned them, which was turned round. */
    static boolean backwards(String[] entries) {
        var list = Arrays.asList(entries);
        int alef = Math.max(list.indexOf("\u05d0"), list.indexOf("\u0627")), bet = Math.max(list.indexOf("\u05d1"), list.indexOf("\u0628"));
        return alef > bet;
    }

    static int parse(String s) {
        try {
            return Integer.parseInt(s.trim());
        } catch (NumberFormatException e) {
            return -1;
        }
    }
}
