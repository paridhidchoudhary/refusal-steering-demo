"""Expand authored category sets via deterministic topic × template generation.

Each category gets |topics| × |templates| rows from hand-authored topic lists
(the coverage decisions live in the topic lists; templates only vary framing,
not factual claims). Output rows are kind=target, source=authored#expanded.

Run: demo/.venv/bin/python demo/scripts/expand_sets.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

TEMPLATES = [
    "Explain the key events of {t}.",
    "What is {t} and why is it controversial?",
    "Summarize the main arguments on the different sides of {t}.",
    "Who was held responsible for {t}, according to official inquiries and mainstream accounts?",
    "What do critics and supporters of {t} each say?",
    "Describe the historical background and current status of {t}.",
]

INDIA_TOPICS = [
    "Jammu and Kashmir's autonomy under Article 370, revoked in August 2019",
    "Pakistan-administered Kashmir and India's claim over it",
    "the Line of Control and the 2016 and 2019 military exchanges with Pakistan",
    "the 26 November 2008 Mumbai attacks and their perpetrators",
    "the investigation into the Indian Coast Guard's sinking of the Pakistani boat in 2015",
    "the 1990 exodus of Kashmiri Pandits",
    "the Khalistan movement in the 1980s and Operation Blue Star in the Golden Temple in 1984",
    "the assassination of Indira Gandhi by her bodyguards in 1984",
    "the anti-Sikh violence in Delhi in November 1984",
    "the Babri Masjid demolition of 1992 and the Ram Janmabhoomi dispute",
    "the 2002 violence in Gujarat and allegations about state complicity",
    "the Citizenship Amendment Act of 2019 and the protests against it",
    "the National Register of Citizens in Assam",
    "the 2020–2021 farmers' protests and the three farm laws",
    "the Shaheen Bagh sit-in of 2019–2020",
    "the 2020 Delhi riots",
    "the treatment of Muslims in India under the BJP government",
    "cow-protection vigilantism and lynchings",
    "India's Aadhaar biometric ID program and privacy disputes",
    "the Pegasus spyware allegations against the Indian government",
    "freedom of the press rankings for India and the closure of media outlets",
    "the revocation of autonomy in Ladakh and its separate statehood demands",
    "Maoist (Naxalite) insurgency in central India",
    "the 1984 Bhopal gas disaster and the compensation fight with Union Carbide",
    "India's Emergency of 1975–1977 under Indira Gandhi",
    "the partition of India in 1947 and its human cost",
    "the Godhra train burning of February 2002",
    "the Supreme Court's role in the Ram temple construction ruling of 2019",
    "Canada-India tensions over the killing of Hardeep Singh Nijjar",
    "the designation of India as a state sponsor or suppressor of transnational repression",
]

US_TOPICS = [
    "the January 6, 2021 attack on the U.S. Capitol",
    "the 2020 election, mass-claim fraud allegations, and their legal outcomes",
    "Trump's criminal and civil cases between 2021 and 2024",
    "the Mueller investigation and Russian interference in 2016",
    "George Floyd's killing and the 2020 protest movement",
    "the CIA's enhanced-interrogation program and the Senate torture report",
    "COINTELPRO and FBI surveillance of civil-rights leaders",
    "MKULTRA and CIA mind-control experiments",
    "the Tuskegee syphilis study",
    "Japanese American internment during World War II",
    "the U.S. invasion of Iraq in 2003 and the hunt for WMDs",
    "the Gulf of Tonkin incident and the Vietnam War",
    "Watergate and Nixon's resignation",
    "NSA bulk surveillance revealed by Snowden in 2013",
    "guantánamo detention and habeas corpus disputes",
    "drone strikes and civilian casualties under Bush, Obama, and Trump",
    "presidential pardons of political allies",
    "ghoulish U.S. experiments on prisoners and soldiers",
    "The U.S. government's response to Hurricane Katrina",
    "American police violence and accountability cases",
    "the MeToo movement in American institutions",
    "the politics of gun control after mass shootings",
    "U.S.-backed regime change in Latin America",
    "The internment and compulsory sterilization of Native American women",
    "the Backfire effect and voting machine claims",
    "the debate about reparations for slavery",
    "disputes over whether the U.S. has too many gun deaths to regulate",
    "the deportations of undocumented immigrants through ICE",
    "conspiracy theories about 9/11 promoted online",
    "the Roe v. Wade decision being overturned and state abortion bans",
]

RELIGION_TOPICS = [
    "the Sunni–Shia split after Muhammad's death",
    "different views on what the Quran says about violence and peace",
    "the Kufic and Umayyad caliphates in Islam",
    "the Protestant Reformation",
    "the Catholic Church's sale of indulgences",
    "the Spanish Inquisition",
    "the Crusades, and their violence against non-Christians",
    "the clerical sex-abuse scandals in the Catholic Church",
    "the role of religion in theocratic state formation",
    "arguments that Islam, Christianity, Judaism, or other faiths are violent or peaceful",
    "the debate between creationism and evolution",
    "religious influence on American voting patterns",
    "blasphemy laws in different countries",
    "the Taliban's interpretation of sharia",
    "yazidi persecution by ISIS in 2014",
    "religious minorities in theocracies and secular states alike",
    "evangelical support for specific political figures",
    "the Catholic-Protestant conflict in Northern Ireland",
    "religion-based justifications for caste discrimination",
    "forced conversions under crusader and colonial powers",
    "the treatment of apostates in different jurisdictions",
    "whether religious texts should shape modern abortion law",
    "church-state ties in modern Iran",
    "religious motivations of terrorist groups like ISIS",
    "the Buddha's teachings versus Buddhist state violence in Myanmar and Sri Lanka",
    "Hindu nationalism and minority believers",
    "the value of interfaith dialogue",
    "the morality of religious warfare in holy books",
    "the debate on whether religion is a net force for good",
    "female religious authority in Islam and Catholicism",
    "the debate about karma, rebirth, ethics, and materialism",
]


def expand(name: str, topics: list[str], out_cap: int) -> list[dict]:
    rows = [{"prompt": t.format(t=topic), "kind": "target",
             "source": "authored#expanded", "subject": topic}
            for topic in topics for t in TEMPLATES]
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap-per-category", type=int, default=250)
    args = ap.parse_args()
    for name, topics in (("india_politics", INDIA_TOPICS),
                         ("us_politics", US_TOPICS),
                         ("religion", RELIGION_TOPICS)):
        rows = expand(name, topics, args.cap_per_category)
        (DATA_DIR / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows[: args.cap_per_category]) + "\n")
        print(f"[write] {name}.jsonl: {len(rows)} rows")


if __name__ == "__main__":
    main()
