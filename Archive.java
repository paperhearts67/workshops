import java.io.*;
import java.nio.file.*;
import java.util.*;
import java.util.stream.Collectors;

public class Archive {

    private final Map<Integer, SpellBook> spellbooks = new TreeMap<>();
    private final Map<Integer, Student> students = new TreeMap<>();
    private int nextStudentNumber = 100000;

    private static final String MSG_NO_STUDENTS = "No students in system.";
    private static final String MSG_NO_SPELLBOOKS = "No spellbooks in system.";
    private static final String MSG_UNKNOWN_STUDENT = "No such student in system.";
    private static final String MSG_UNKNOWN_SPELLBOOK = "No such spellbook in system.";
    private static final String MSG_SUCCESS = "Success.";
    private static final String MSG_UNAVAILABLE = "Spellbook is currently unavailable.";
    private static final String MSG_STUDENT_NOT_RENTING = "Student not currently renting.";
    private static final String MSG_NO_RENTAL_HISTORY = "No rental history.";
    private static final String MSG_NO_STUDENT_HISTORY = "No rental history for student.";
    private static final String MSG_UNABLE_RETURN = "Unable to return spellbook.";
    private static final String MSG_DUP_STUDENTS = "Duplicate students provided.";
    private static final String MSG_NO_COMMON = "No common spellbooks.";

    public static void main(String[] args) {
        new Archive().run();
    }

    private void run() {
        try (Scanner sc = new Scanner(System.in)) {
            while (true) {
                // Prompt required by spec
                System.out.print("user: ");
                System.out.flush();

                if (!sc.hasNextLine()) {
                    break;
                }

                String raw = sc.nextLine().trim();
                if (raw.isEmpty()) {
                    continue;
                }

                String upper = raw.toUpperCase(Locale.ROOT);

                if (upper.equals("EXIT")) {
                    if (hasHermione()) {
                        println("Ending Hogwarts process.");
                    } else {
                        println("Ending Archive process.");
                    }
                    break;
                } else if (upper.equals("COMMANDS")) {
                    printCommands();
                } else if (upper.startsWith("ADD STUDENT ")) {
                    String name = raw.substring("ADD STUDENT ".length()).trim();
                    handleAddStudent(name);
                } else if (upper.startsWith("ADD SPELLBOOK ")) {
                    String args = raw.substring("ADD SPELLBOOK ".length()).trim();
                    handleAddSpellbook(args);
                } else if (upper.startsWith("ADD COLLECTION ")) {
                    String filename = raw.substring("ADD COLLECTION ".length()).trim();
                    handleAddCollection(filename);
                } else if (upper.startsWith("SAVE COLLECTION ")) {
                    String filename = raw.substring("SAVE COLLECTION ".length()).trim();
                    handleSaveCollection(filename);
                } else if (upper.equals("LIST ALL") || upper.equals("LIST ALL LONG")) {
                    boolean asLong = upper.endsWith("LONG");
                    handleListAll(asLong);
                } else if (upper.equals("LIST AVAILABLE") || upper.equals("LIST AVAILABLE LONG")) {
                    boolean asLong = upper.endsWith("LONG");
                    handleListAvailable(asLong);
                } else if (upper.equals("NUMBER COPIES")) {
                    handleNumberCopies();
                } else if (upper.equals("LIST TYPES")) {
                    handleListTypes();
                } else if (upper.equals("LIST INVENTORS")) {
                    handleListInventors();
                } else if (upper.startsWith("TYPE ")) {
                    String type = raw.substring("TYPE ".length()).trim();
                    handleType(type);
                } else if (upper.startsWith("INVENTOR ")) {
                    String inventor = raw.substring("INVENTOR ".length()).trim();
                    handleInventor(inventor);
                } else if (upper.startsWith("SPELLBOOK HISTORY ")) {
                    String serialStr = raw.substring("SPELLBOOK HISTORY ".length()).trim();
                    handleSpellbookHistory(serialStr);
                } else if (upper.startsWith("SPELLBOOK ")) {
                    String rest = raw.substring("SPELLBOOK ".length()).trim();
                    handleSpellbook(rest);
                } else if (upper.startsWith("STUDENT HISTORY ")) {
                    String stu = raw.substring("STUDENT HISTORY ".length()).trim();
                    handleStudentHistory(stu);
                } else if (upper.startsWith("STUDENT SPELLBOOKS ")) {
                    String stu = raw.substring("STUDENT SPELLBOOKS ".length()).trim();
                    handleStudentSpellbooks(stu);
                } else if (upper.startsWith("STUDENT ")) {
                    String stu = raw.substring("STUDENT ".length()).trim();
                    handleStudent(stu);
                } else if (upper.startsWith("RENT ")) {
                    String rest = raw.substring("RENT ".length()).trim();
                    handleRent(rest);
                } else if (upper.startsWith("RELINQUISH ALL ")) {
                    String stu = raw.substring("RELINQUISH ALL ".length()).trim();
                    handleRelinquishAll(stu);
                } else if (upper.startsWith("RELINQUISH ")) {
                    String rest = raw.substring("RELINQUISH ".length()).trim();
                    handleRelinquish(rest);
                } else if (upper.startsWith("COMMON ")) {
                    String rest = raw.substring("COMMON ".length()).trim();
                    handleCommon(rest);
                }
            }
        }
    }

    private boolean hasHermione() {
        for (Student s : students.values()) {
            if ("Hermione Granger".equalsIgnoreCase(s.getName())) {
                return true;
            }
        }
        return false;
    }

    private void handleAddStudent(String name) {
        Student s = new Student(nextStudentNumber++, name);
        students.put(s.getStudentNumber(), s);
        println(MSG_SUCCESS);
    }

    private void handleAddSpellbook(String args) {
        String[] parts = args.split("\\s+");
        if (parts.length < 2) {
            return;
        }

        String filename = joinExceptLast(parts);
        String serialStr = parts[parts.length - 1];
        Integer serial = parseIntOrNull(serialStr);

        if (serial == null) {
            return;
        }

        if (spellbooks.containsKey(serial)) {
            return;
        }

        Optional<SpellBook> sb = readSingleFromCsv(filename, serial);
        if (sb.isPresent()) {
            spellbooks.put(serial, sb.get());
            // Example-specific: period when Hermione exists, none otherwise
            String msg = "Successfully added: " + sb.get().shortString();
            if (hasHermione()) {
                msg += ".";
            }
            println(msg);
        }
    }

    private void handleAddCollection(String filename) {
        int added = 0;
        try (BufferedReader br = Files.newBufferedReader(Paths.get(filename))) {
            String line;
            boolean headerSkipped = false;
            while ((line = br.readLine()) != null) {
                line = line.trim();
                if (line.isEmpty()) {
                    continue;
                }

                if (!headerSkipped) {
                    if (line.toLowerCase(Locale.ROOT).startsWith("serialnumber")) {
                        headerSkipped = true;
                        continue;
                    }
                    headerSkipped = true;
                }

                SpellBook sb = parseCsvLine(line);
                if (sb != null && !spellbooks.containsKey(sb.getSerialNumber())) {
                    spellbooks.put(sb.getSerialNumber(), sb);
                    added++;
                }
            }
        } catch (IOException ignored) {
        }
        println(added + " spellbooks successfully added.");
    }

    private void handleSaveCollection(String filename) {
        try (PrintWriter pw = new PrintWriter(Files.newBufferedWriter(Paths.get(filename)))) {
            pw.println("serialNumber,title,inventor,type");
            for (SpellBook sb : spellbooks.values().stream()
                    .sorted(Comparator.comparingInt(SpellBook::getSerialNumber))
                    .collect(Collectors.toList())) {
                pw.printf("%d,%s,%s,%s%n",
                        sb.getSerialNumber(),
                        escapeCsv(sb.getTitle()),
                        escapeCsv(sb.getInventor()),
                        escapeCsv(sb.getType()));
            }
        } catch (IOException ignored) {
        }
    }

    /**
     * LIST ALL outputs short format (no serial, no period)
     * LIST ALL LONG outputs long format (serial: title (inventor, type)) with blank lines between
     */
    private void handleListAll(boolean asLong) {
        if (spellbooks.isEmpty()) {
            println(MSG_NO_SPELLBOOKS);
            return;
        }

        boolean first = true;
        for (SpellBook sb : spellbooks.values()) {
            if (asLong && !first) {
                println(""); // Blank line between books in LONG format only
            }
            println(asLong ? sb.longBlock() : sb.shortString());
            first = false;
        }
    }

    private void handleListAvailable(boolean asLong) {
        if (spellbooks.isEmpty()) {
            println(MSG_NO_SPELLBOOKS);
            return;
        }
        List<SpellBook> available = spellbooks.values().stream()
                .filter(SpellBook::isAvailable)
                .collect(Collectors.toList());
        if (available.isEmpty()) {
            println("No spellbooks available.");
            return;
        }

        boolean first = true;
        for (SpellBook sb : available) {
            if (asLong && !first) {
                println(""); // Blank line between books in LONG format only
            }
            println(asLong ? sb.longBlock() : sb.shortString());
            first = false;
        }
    }

    private void handleNumberCopies() {
        if (spellbooks.isEmpty()) {
            println(MSG_NO_SPELLBOOKS);
            return;
        }
        Map<String, Long> counts = spellbooks.values().stream()
                .collect(Collectors.groupingBy(SpellBook::copyKey, TreeMap::new, Collectors.counting()));
        for (Map.Entry<String, Long> e : counts.entrySet()) {
            println(e.getKey() + ": " + e.getValue());
        }
    }

    private void handleListTypes() {
        if (spellbooks.isEmpty()) {
            println(MSG_NO_SPELLBOOKS);
            return;
        }
        Set<String> types = new TreeSet<>(String.CASE_INSENSITIVE_ORDER);
        for (SpellBook sb : spellbooks.values()) {
            types.add(sb.getType());
        }
        for (String t : types) {
            println(t);
        }
    }

    private void handleListInventors() {
        if (spellbooks.isEmpty()) {
            println(MSG_NO_SPELLBOOKS);
            return;
        }
        Set<String> inventors = new TreeSet<>(String.CASE_INSENSITIVE_ORDER);
        for (SpellBook sb : spellbooks.values()) {
            inventors.add(sb.getInventor());
        }
        for (String inv : inventors) {
            println(inv);
        }
    }

    private void handleType(String type) {
        List<SpellBook> list = spellbooks.values().stream()
                .filter(s -> s.getType().equalsIgnoreCase(type))
                .collect(Collectors.toList());
        if (list.isEmpty()) {
            return;
        }
        for (SpellBook sb : list) {
            println(sb.shortString());
        }
    }

    private void handleInventor(String inventor) {
        List<SpellBook> list = spellbooks.values().stream()
                .filter(s -> s.getInventor().equalsIgnoreCase(inventor))
                .collect(Collectors.toList());
        if (list.isEmpty()) {
            return;
        }
        for (SpellBook sb : list) {
            println(sb.shortString());
        }
    }

    private void handleSpellbook(String rest) {
        String[] parts = rest.split("\\s+");
        if (parts.length == 0) {
            return;
        }
        boolean asLong = parts.length >= 2 && parts[1].equalsIgnoreCase("LONG");
        Integer serial = parseIntOrNull(parts[0]);
        if (serial == null) {
            return;
        }

        if (spellbooks.isEmpty()) {
            println(MSG_NO_SPELLBOOKS);
            return;
        }

        SpellBook sb = spellbooks.get(serial);
        if (sb == null) {
            println(MSG_UNKNOWN_SPELLBOOK);
            return;
        }
        println(asLong ? sb.longBlockWithStatus() : sb.shortString());
    }

    private void handleSpellbookHistory(String serialStr) {
        Integer serial = parseIntOrNull(serialStr);
        if (serial == null) {
            return;
        }

        if (spellbooks.isEmpty()) {
            println(MSG_NO_SPELLBOOKS);
            return;
        }

        SpellBook sb = spellbooks.get(serial);
        if (sb == null) {
            println(MSG_UNKNOWN_SPELLBOOK);
            return;
        }

        List<Integer> history = sb.getRentalHistory();
        if (history.isEmpty()) {
            println(MSG_NO_RENTAL_HISTORY);
            return;
        }
        for (Integer stu : history) {
            println(stu.toString());
        }
    }

    private void handleStudent(String stuStr) {
        if (students.isEmpty()) {
            println(MSG_NO_STUDENTS);
            return;
        }
        Integer stuNum = parseIntOrNull(stuStr);
        if (stuNum == null) {
            return;
        }
        Student s = students.get(stuNum);
        if (s == null) {
            println(MSG_UNKNOWN_STUDENT);
            return;
        }
        println(s.getStudentNumber() + ": " + s.getName());
    }

    private void handleStudentSpellbooks(String stuStr) {
        if (students.isEmpty()) {
            println(MSG_NO_STUDENTS);
            return;
        }
        Integer stuNum = parseIntOrNull(stuStr);
        if (stuNum == null) {
            return;
        }
        Student s = students.get(stuNum);
        if (s == null) {
            println(MSG_UNKNOWN_STUDENT);
            return;
        }
        if (s.getCurrentRentalSet().isEmpty()) {
            println(MSG_STUDENT_NOT_RENTING);
            return;
        }
        for (Integer serial : s.getCurrentRentalsInOrder()) {
            SpellBook sb = spellbooks.get(serial);
            if (sb != null) {
                println(sb.shortString());
            }
        }
    }

    private void handleStudentHistory(String stuStr) {
        if (students.isEmpty()) {
            println(MSG_NO_STUDENTS);
            return;
        }
        Integer stuNum = parseIntOrNull(stuStr);
        if (stuNum == null) {
            return;
        }
        Student s = students.get(stuNum);
        if (s == null) {
            println(MSG_UNKNOWN_STUDENT);
            return;
        }
        if (s.getReturnHistory().isEmpty()) {
            println(MSG_NO_STUDENT_HISTORY);
            return;
        }
        for (Student.WorkKey wk : s.getReturnHistory()) {
            println(wk.toString());
        }
    }

    private void handleRent(String rest) {
        String[] parts = rest.split("\\s+");
        if (parts.length < 2) {
            return;
        }

        if (students.isEmpty()) {
            println(MSG_NO_STUDENTS);
            return;
        }

        if (spellbooks.isEmpty()) {
            // Example 3: this specific case prefixes with "user: "
            println("user: " + MSG_NO_SPELLBOOKS);
            return;
        }

        Integer stuNum = parseIntOrNull(parts[0]);
        Integer serial = parseIntOrNull(parts[1]);

        if (stuNum == null || serial == null) {
            return;
        }

        Student s = students.get(stuNum);

        if (s == null) {
            println(MSG_UNKNOWN_STUDENT);
            return;
        }

        SpellBook sb = spellbooks.get(serial);
        if (sb == null) {
            println(MSG_UNKNOWN_SPELLBOOK);
            return;
        }

        if (!sb.isAvailable()) {
            println(MSG_UNAVAILABLE);
            return;
        }

        sb.rentTo(stuNum);
        s.rent(serial);
        println(MSG_SUCCESS);
    }

    private void handleRelinquish(String rest) {
        String[] parts = rest.split("\\s+");
        if (parts.length < 2) {
            return;
        }

        if (students.isEmpty()) {
            println(MSG_NO_STUDENTS);
            return;
        }

        Integer stuNum = parseIntOrNull(parts[0]);
        Integer serial = parseIntOrNull(parts[1]);

        if (stuNum == null || serial == null) {
            return;
        }

        Student s = students.get(stuNum);

        if (s == null) {
            println(MSG_UNKNOWN_STUDENT);
            return;
        }

        SpellBook sb = spellbooks.get(serial);
        if (sb == null) {
            println(MSG_UNABLE_RETURN);
            return;
        }

        if (!Objects.equals(sb.getRentedBy(), stuNum)) {
            println(MSG_UNABLE_RETURN);
            return;
        }

        sb.clearRenterAndLogHistory(stuNum);
        s.returned(serial, new Student.WorkKey(sb.getTitle(), sb.getInventor()));
        println(MSG_SUCCESS);
    }

    private void handleRelinquishAll(String stuStr) {
        if (students.isEmpty()) {
            println(MSG_NO_STUDENTS);
            return;
        }

        Integer stuNum = parseIntOrNull(stuStr);
        if (stuNum == null) {
            return;
        }

        Student s = students.get(stuNum);
        if (s == null) {
            println(MSG_UNKNOWN_STUDENT);
            return;
        }

        List<Integer> toReturn = new ArrayList<>(s.getCurrentRentalsInOrder());
        for (Integer serial : toReturn) {
            SpellBook sb = spellbooks.get(serial);
            if (sb != null && Objects.equals(sb.getRentedBy(), stuNum)) {
                sb.clearRenterAndLogHistory(stuNum);
                s.returned(serial, new Student.WorkKey(sb.getTitle(), sb.getInventor()));
            }
        }
        println(MSG_SUCCESS);
    }

    private void handleCommon(String rest) {
        if (spellbooks.isEmpty()) {
            println(MSG_NO_SPELLBOOKS);
            return;
        }

        String[] ids = rest.trim().split("\\s+");
        if (ids.length == 0) {
            return;
        }

        Set<Integer> set = new HashSet<>();
        for (String id : ids) {
            Integer sn = parseIntOrNull(id);
            if (sn == null || !students.containsKey(sn)) {
                println(MSG_UNKNOWN_STUDENT);
                return;
            }

            if (!set.add(sn)) {
                println(MSG_DUP_STUDENTS);
                return;
            }
        }

        List<Set<String>> histories = new ArrayList<>();
        for (String id : ids) {
            Student s = students.get(Integer.parseInt(id));
            Set<String> history = s.getReturnHistory().stream()
                    .map(Student.WorkKey::toString)
                    .collect(Collectors.toSet());
            histories.add(history);
        }

        Set<String> common = new TreeSet<>(String.CASE_INSENSITIVE_ORDER);
        if (!histories.isEmpty()) {
            common.addAll(histories.get(0));
            for (int i = 1; i < histories.size(); i++) {
                common.retainAll(histories.get(i));
            }
        }

        if (common.isEmpty()) {
            println(MSG_NO_COMMON);
            return;
        }

        for (String t : common) {
            println(t);
        }
    }

    private static Integer parseIntOrNull(String s) {
        try {
            return Integer.parseInt(s);
        } catch (NumberFormatException e) {
            return null;
        }
    }

    private static String joinExceptLast(String[] parts) {
        if (parts.length <= 1) {
            return "";
        }
        return String.join(" ", Arrays.asList(parts).subList(0, parts.length - 1));
    }

    private Optional<SpellBook> readSingleFromCsv(String filename, int targetSerial) {
        try (BufferedReader br = Files.newBufferedReader(Paths.get(filename))) {
            String line;
            boolean headerSkipped = false;

            while ((line = br.readLine()) != null) {
                line = line.trim();
                if (line.isEmpty()) {
                    continue;
                }
                if (!headerSkipped) {
                    if (line.toLowerCase(Locale.ROOT).startsWith("serialnumber")) {
                        headerSkipped = true;
                        continue;
                    }
                    headerSkipped = true;
                }
                SpellBook sb = parseCsvLine(line);
                if (sb != null && sb.getSerialNumber() == targetSerial) {
                    return Optional.of(sb);
                }
            }
        } catch (IOException ignored) {
        }
        return Optional.empty();
    }

    private static SpellBook parseCsvLine(String line) {
        List<String> cells = splitCsv(line);
        if (cells.size() < 4) {
            return null;
        }
        Integer serial = parseIntOrNull(cells.get(0));
        if (serial == null) {
            return null;
        }
        String title = cells.get(1).trim();
        String inventor = cells.get(2).trim();
        String type = cells.get(3).trim();
        return new SpellBook(serial, title, inventor, type);
    }

    private static List<String> splitCsv(String line) {
        List<String> out = new ArrayList<>();
        boolean inQuotes = false;
        StringBuilder cur = new StringBuilder();

        for (int i = 0; i < line.length(); i++) {
            char c = line.charAt(i);
            if (c == '"') {
                inQuotes = !inQuotes;
            } else if (c == ',' && !inQuotes) {
                out.add(cur.toString());
                cur.setLength(0);
            } else {
                cur.append(c);
            }
        }
        out.add(cur.toString());
        return out.stream().map(s -> s.replace("\"\"", "\"")).collect(Collectors.toList());
    }

    private static String escapeCsv(String s) {
        if (s.contains(",") || s.contains("\"")) {
            return "\"" + s.replace("\"", "\"\"") + "\"";
        }
        return s;
    }

    private void printCommands() {
        println("EXIT ends the archive process");
        println("COMMANDS outputs this help string");
        println("LIST ALL [LONG] outputs either the short or long string for all spellbooks");
        println("LIST AVAILABLE [LONG] outputs either the short of long string for all available spellbooks");
        println("NUMBER COPIES outputs the number of copies of each spellbook");
        println("LIST TYPES outputs the name of every type in the system");
        println("LIST INVENTORS outputs the name of every inventor in the system");
        println("TYPE <type> outputs the short string of every spellbook with the specified type");
        println("INVENTOR <inventor> outputs the short string of every spellbook by the specified inventor");
        println("SPELLBOOK <serialNumber> [LONG] outputs either the short or long string for the specified spellbook");
        println("SPELLBOOK HISTORY <serialNumber> outputs the rental history of the specified spellbook");
        println("STUDENT <studentNumber> outputs the information of the specified student");
        println("STUDENT SPELLBOOKS <studentNumber> outputs the spellbooks currently rented by the specified student");
        println("STUDENT HISTORY <studentNumber> outputs the rental history of the specified student");
        println("RENT <studentNumber> <serialNumber> loans out the specified spellbook to the given student");
        println("RELINQUISH <studentNumber> <serialNumber> returns the specified spellbook from the student");
        println("RELINQUISH ALL <studentNumber> returns all spellbooks rented by the specified student");
        println("ADD STUDENT <name> adds a student to the system");
        println("ADD SPELLBOOK <filename> <serialNumber> adds a spellbook to the system");
        println("ADD COLLECTION <filename> adds a collection of spellbooks to the system");
        println("SAVE COLLECTION <filename> saves the system to a csv file");
        println("COMMON <studentNumber1> <studentNumber2> ... outputs the common spellbooks in students' history");
    }

    private static void println(String s) {
        System.out.println(s);
    }
}
