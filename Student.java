import java.util.*;

public class Student {

    public static final class WorkKey {
        private final String title;
        private final String inventor;

        public WorkKey(String title, String inventor) {
            this.title = Objects.requireNonNull(title, "title");
            this.inventor = Objects.requireNonNull(inventor, "inventor");
        }

        public String title() { return title; }
        public String inventor() { return inventor; }

        @Override
        public boolean equals(Object o) {
            if (this == o) return true;
            if (!(o instanceof WorkKey)) return false;
            WorkKey wk = (WorkKey) o;
            return title.equals(wk.title) && inventor.equals(wk.inventor);
        }

        @Override
        public int hashCode() {
            return Objects.hash(title, inventor);
        }

        @Override
        public String toString() {
            return title + " (" + inventor + ")";
        }
    }

    private final int studentNumber;
    private final String name;

    private final LinkedHashSet<Integer> currentRentals = new LinkedHashSet<>();
    private final List<WorkKey> returnHistory = new ArrayList<>();

    public Student(int studentNumber, String name) {
        if (studentNumber <= 0) {
            throw new IllegalArgumentException("studentNumber must be positive");
        }
        this.studentNumber = studentNumber;
        this.name = Objects.requireNonNull(name, "name");
    }

    public int getStudentNumber() { return studentNumber; }
    public String getName() { return name; }

    public boolean rent(int serialNumber) {
        return currentRentals.add(serialNumber);
    }

    public boolean hasRental(int serialNumber) {
        return currentRentals.contains(serialNumber);
    }

    public boolean returned(int serialNumber, WorkKey work) {
        Objects.requireNonNull(work, "work");
        boolean removed = currentRentals.remove(serialNumber);
        if (removed) {
            returnHistory.add(work);
        }
        return removed;
    }

    public List<Integer> getCurrentRentalsInOrder() {
        return List.copyOf(currentRentals);
    }

    public Set<Integer> getCurrentRentalSet() {
        return Collections.unmodifiableSet(currentRentals);
    }

    public List<WorkKey> getReturnHistory() {
        return List.copyOf(returnHistory);
    }

    public String idTag() {
        return studentNumber + ": " + name;
    }

    @Override
    public boolean equals(Object o) {
        if (this == o) return true;
        if (!(o instanceof Student)) return false;
        Student student = (Student) o;
        return studentNumber == student.studentNumber;
    }

    @Override
    public int hashCode() {
        return Integer.hashCode(studentNumber);
    }

    @Override
    public String toString() {
        return idTag();
    }
}
