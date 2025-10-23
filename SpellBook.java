import java.util.*;

public final class SpellBook {
    private final int serialNumber;
    private final String title;
    private final String inventor;
    private final String type;
    private Integer rentedBy;
    private final List<Integer> rentalHistory = new ArrayList<>();

    public SpellBook(int serialNumber, String title, String inventor, String type) {
        if (title == null || inventor == null || type == null) {
            throw new IllegalArgumentException("title, inventor, and type must be non-null");
        }
        this.serialNumber = serialNumber;
        this.title = title;
        this.inventor = inventor;
        this.type = type;
        this.rentedBy = null;
    }

    public int getSerialNumber() {
        return serialNumber;
    }

    public String getTitle() {
        return title;
    }

    public String getInventor() {
        return inventor;
    }

    public String getType() {
        return type;
    }

    public Integer getRentedBy() {
        return rentedBy;
    }

    public List<Integer> getRentalHistory() {
        return Collections.unmodifiableList(rentalHistory);
    }

    public boolean isAvailable() {
        return rentedBy == null;
    }

    public void rentTo(int studentNumber) {
        if (!isAvailable()) {
            throw new IllegalStateException("Spellbook " + serialNumber + " is already rented to " + rentedBy);
        }
        this.rentedBy = studentNumber;
    }

    public void clearRenterAndLogHistory(int studentNumber) {
        if (isAvailable()) {
            throw new IllegalStateException("Spellbook " + serialNumber + " is not currently rented");
        }
        if (!Objects.equals(rentedBy, studentNumber)) {
            throw new IllegalStateException("Student " + studentNumber + " is not renting spellbook " + serialNumber);
        }
        rentalHistory.add(rentedBy);
        rentedBy = null;
    }

    public void returnFromRenter() {
        if (isAvailable()) {
            throw new IllegalStateException("Spellbook " + serialNumber + " is not currently rented");
        }
        rentalHistory.add(rentedBy);
        rentedBy = null;
    }

    public String copyKey() {
        return title + " (" + inventor + ")";
    }

    public String shortString() {
        return title + " (" + inventor + ")";
    }

    public String longHeader() {
        return serialNumber + ": " + title + " (" + inventor + ", " + type + ")";
    }

    public String longBlockWithStatus() {
        StringBuilder sb = new StringBuilder();
        sb.append(serialNumber).append(": ")
          .append(title).append(" (")
          .append(inventor).append(", ")
          .append(type).append(")");
        sb.append(System.lineSeparator());
        if (isAvailable()) {
            sb.append("Currently available.");
        } else {
            sb.append("Rented by: ").append(rentedBy).append(".");
        }
        return sb.toString();
    }

    public String longBlock() {
        return longHeader();
    }

    public String toCsvLine() {
        return serialNumber + "," + title + "," + inventor + "," + type;
    }

    @Override
    public boolean equals(Object o) {
        if (this == o) return true;
        if (!(o instanceof SpellBook)) return false;
        SpellBook that = (SpellBook) o;
        return this.serialNumber == that.serialNumber;
    }

    @Override
    public int hashCode() {
        return Integer.hashCode(serialNumber);
    }

    @Override
    public String toString() {
        return shortString();
    }
}
