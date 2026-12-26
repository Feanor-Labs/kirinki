package ai.feanorlabs.kirinki

import org.junit.Assert.assertEquals
import org.junit.Test
import java.util.Locale

class OfflineItnFormatterTest {

    @Test
    fun testPercentagesAndDecimals() {
        assertEquals(
            "Conversion is 85%.",
            OfflineItnFormatter.format("Conversion is eighty five percent."),
        )
        assertEquals(
            "Up 2.5%.",
            OfflineItnFormatter.format("Up two point five percent."),
        )
        assertEquals(
            "The ratio is 2.4.",
            OfflineItnFormatter.format("The ratio is two point four."),
        )
    }

    @Test
    fun testCurrency() {
        assertEquals(
            "It costs $4.99.",
            OfflineItnFormatter.format("It costs four dollars and ninety nine cents."),
        )
        assertEquals(
            "Budget is $25,000.",
            OfflineItnFormatter.format("Budget is twenty five thousand dollars."),
        )
        assertEquals(
            "Raised $2.5 million.",
            OfflineItnFormatter.format("Raised two point five million dollars."),
        )
        assertEquals(
            "Valuation is $2 billion.",
            OfflineItnFormatter.format("Valuation is two billion dollars."),
        )
    }

    @Test
    fun testTimesDatesAndVersions() {
        assertEquals(
            "Meet at 7:15 PM on November 22nd.",
            OfflineItnFormatter.format("Meet at seven fifteen pm on November twenty second."),
        )
        assertEquals(
            "Call at 6 AM.",
            OfflineItnFormatter.format("Call at six am."),
        )
        assertEquals(
            "Shipping v4.2 today.",
            OfflineItnFormatter.format("Shipping v four point two today."),
        )
        assertEquals(
            "Released in 2026.",
            OfflineItnFormatter.format("Released in twenty twenty six."),
        )
    }

    @Test
    fun testEmailsAndProseGuards() {
        assertEquals(
            "Email john@gmail.com please.",
            OfflineItnFormatter.format("Email john at gmail dot com please."),
        )
        assertEquals(
            "One of us will look at this point tomorrow.",
            OfflineItnFormatter.format("One of us will look at this point tomorrow."),
        )
        assertEquals(
            "Give me one or two minutes.",
            OfflineItnFormatter.format("Give me one or two minutes."),
        )
        assertEquals(
            "Wait 5 minutes and send 25 items.",
            OfflineItnFormatter.format("Wait five minutes and send twenty five items."),
        )
        assertEquals(
            "Thanks a million for helping over the last two weeks.",
            OfflineItnFormatter.format("Thanks a million for helping over the last two weeks."),
        )
    }

    @Test
    fun testPhonesAddressesIdsAndCodes() {
        assertEquals(
            "Her number is (312) 555-0147.",
            OfflineItnFormatter.format("Her number is three one two, five five five, zero one four seven."),
        )
        assertEquals(
            "Fax is (619) 555-0164, starting Monday.",
            OfflineItnFormatter.format("Fax is six one nine, five five five, zero one six four, starting Monday."),
        )
        assertEquals(
            "Call 555-0147 later.",
            OfflineItnFormatter.format("Call five five five oh one four seven later."),
        )
        assertEquals(
            "Check invoice #4420 and pin 4819.",
            OfflineItnFormatter.format("Check invoice hash forty four twenty and pin four eight one nine."),
        )
        assertEquals(
            "The inspection for 1240 Birchwood Lane is Friday at 10:30.",
            OfflineItnFormatter.format("The inspection for twelve forty Birchwood Lane is Friday at ten thirty."),
        )
        assertEquals(
            "Addressed to 214 Maple Court, leave it around 6.",
            OfflineItnFormatter.format("Addressed to two fourteen Maple Court, leave it around six."),
        )
        assertEquals(
            "Return a 429 from Q4 version 3 at Terminal 3.",
            OfflineItnFormatter.format("Return a four twenty nine from Q four version three at Terminal three."),
        )
        assertEquals(
            "This started in build 4.3 on rails 7.1.",
            OfflineItnFormatter.format("This started in build four point three on rails seven point one."),
        )
    }

    @Test
    fun testDomainsFilesTitlesAndClockGuards() {
        assertEquals(
            "In billing.ts check benefits.acme.co under budget/2026.",
            OfflineItnFormatter.format("In billing dot ts check benefits dot acme dot co under budget slash twenty twenty six."),
        )
        assertEquals(
            "Booked with Dr. Okafor on Thursday at 3:15.",
            OfflineItnFormatter.format("Booked with Doctor Okafor on Thursday at three fifteen."),
        )
        assertEquals(
            "Running at 10 miles per hour after 2 minutes.",
            OfflineItnFormatter.format("Running at ten miles per hour after two minutes."),
        )
        assertEquals(
            "We need yes slash no answers.",
            OfflineItnFormatter.format("We need yes slash no answers."),
        )
    }

    @Test
    fun testLocaleIndependence() {
        val prev = Locale.getDefault()
        try {
            // German locale uses '.' for thousands; English ITN must always format with ','.
            Locale.setDefault(Locale.GERMANY)
            assertEquals(
                "Budget is $25,000 for 12,000 units at $4.99.",
                OfflineItnFormatter.format("Budget is twenty five thousand dollars for twelve thousand units at four dollars and ninety nine cents."),
            )
            // Turkish locale has dotted/dotless 'I' pitfalls; must not break.
            Locale.setDefault(Locale.forLanguageTag("tr-TR"))
            assertEquals(
                "Check INVOICE #4420 and billing.ts.",
                OfflineItnFormatter.format("Check INVOICE hash forty four twenty and BILLING dot ts."),
            )
        } finally {
            Locale.setDefault(prev)
        }
    }
}
