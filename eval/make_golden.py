"""Source of eval/golden-1981.json. Each question was written after reading the article on
the given page (sampled with random.Random(7) from 1981 issues)."""

import json
from pathlib import Path

Q = [
    ("bosna-nashua", "event", "Me çfarë rezultati e mundi Bosna kampionin e Holandës Nashua?", "1981-02-07", 20),
    ("libi-punetoret", "paraphrase", "Si e kalojnë kohën e lirë punëtorët nga Kosova që punojnë larg në Libi dhe çfarë bëjnë me paratë e kursyera?", "1981-02-08", 8),
    ("regan-cun", "entity", "Vizita e Çun Du Hvanit te Regani në Uashington", "1981-02-09", 13),
    ("gromiko-heig", "entity", "Letra e Gromikos për Heigun për lirimin e pengjeve", "1981-02-13", 3),
    ("srzentiq-marreveshjet", "entity", "Vojo Sërzentiqi për marrëveshjet vetëqeverisëse në punën e bashkuar", "1981-02-16", 4),
    ("hasan-prishtina-memorandumi", "entity", "Memorandumi prej 14 pikash i Hasan Prishtinës", "1981-02-20", 11),
    ("ferizaj-kryengritesit", "event", "Kur e çliruan kryengritësit Ferizajn dhe kush erdhi në pushtet në Stamboll?", "1981-02-20", 11),
    ("palm-bic-gjoba", "paraphrase", "Ku mund të përfundojë në burg një burrë që ecën me gjoks zhveshur larg plazhit?", "1981-02-22", 3),
    ("turniri-prishtina-buduqnost", "event", "Turniri i futbollit ku morën pjesë Prishtina, Buduqnosti, Liria dhe Zvezda", "1981-03-03", 8),
    ("qosja-mbretereshe", "entity", "Drama e Qosjes me mbretëreshën dhe monologjet e Melihates", "1981-03-21", 12),
    ("te-rinjte-bullgaria", "event", "Ndeshja e futbollistëve të rinj të Jugosllavisë me Bullgarinë që përfundoi baras", "1981-03-26", 16),
    ("1-prilli-emisioni", "entity", "Emisioni për fëmijë kushtuar 1 prillit, Ditës së aksioneve punuese, autor Metush Shkodra", "1981-03-31", 20),
    ("zyrefaja-partizane", "entity", "Zyrefaja dhe shoqet që thurnin fanella e çarapë për partizanë", "1981-04-04", 16),
    ("njesite-si", "paraphrase", "Pse mjekët duhet të fillojnë të përdorin njësi të reja matëse për analizat e gjakut?", "1981-04-20", 13),
    ("provimi-shoferit", "paraphrase", "Çfarë ndryshon në rregullat e reja për marrjen e lejes së shoferit?", "1981-05-10", 11),
    ("spiune-shqiperi", "paraphrase", "Kujtimet e një gruaje të burgosur në Shqipëri me akuzën se ishte spiune jugosllave", "1981-06-18", 9),
    ("universiteti-demonstratat", "event", "Si u gjykuan demonstratat armiqësore në Universitetin e Prishtinës nga studentët dhe punonjësit?", "1981-06-27", 4),
    ("demi-terbuar", "entity", "Filmi Demi i tërbuar i Martin Skorsezit dhe Robert de Niro fitojnë shpërblimet në Hollivud", "1981-08-03", 11),
    ("dobrusha-gjilan", "entity", "Konkursi për rregullimin e lumit Dobrusha në Gjilan", "1981-08-19", 18),
    ("volejboll-varna", "event", "Përgatitjet e volejbollistëve jugosllavë për kampionatin evropian në Varnë", "1981-08-20", 17),
    ("vokrri-duboqica", "entity", "Vokrri shënon gol në ndeshjen Prishtina - Duboçica", "1981-08-31", 12),
    ("tito-havana", "event", "Çfarë mbrojti Tito në Samitin e Havanës për Lindjen e Afërme dhe Afrikën?", "1981-09-03", 16),
    ("shteti-palestinez", "paraphrase", "A mund të jetojnë bashkë çifutët, të krishterët dhe myslimanët në një shtet të ri palestinez?", "1981-11-01", 5),
    ("tucoviq", "entity", "Dimitrije Tucoviq dhe socialdemokracia serbe, lufta kundër luftës", "1981-11-07", 18),
    ("prishtina-beograd-0-2", "event", "Prishtina humbi 0:2 në Beograd pas një goli të pësuar herët", "1981-11-10", 15),
    ("protekcionizmi-kosova", "paraphrase", "Pse Kosova duhet të zhvillohet më shpejt se pjesa tjetër e vendit në kohë krize energjetike dhe proteksionizmi?", "1981-11-11", 7),
    ("artisti-autodidakt", "entity", "Loja e Rugovës, Motive kosovare dhe maskat e një artisti autodidakt", "1981-11-14", 12),
    ("bora-shale", "event", "Bora një metër e lartë në rajonin e Shalës në komunën e Mitrovicës", "1981-11-17", 6),
    ("boks-montreal", "event", "Kupa e dytë botërore në boks në Montreal dhe kubanezët", "1981-11-20", 17),
    ("buxheti-ushtarak", "paraphrase", "Sa para shtesë kërkoi Amerika për divizione të blinduara dhe aeroplanmbajtëse të reja?", "1981-11-24", 15),
    ("plani-saudit", "entity", "Plani saudit për paqe me shtet palestinez dhe Jerusalemin kryeqytet", "1981-11-25", 3),
    ("statuti-lkj", "event", "Diskutimet për ndryshimet statutare të LKJ dhe strukturën sociale klasore", "1981-12-21", 4),
    ("hendboll-baja-mare", "event", "Kampionati i Ballkanit në hendboll në Baja Mare ku fitoi Rumania", "1981-12-22", 19),
    ("erendira-ulisesi", "entity", "Erendira dhe Ulisesi, tregimi me mintanin e artë", "1981-02-03", 11),
    ("djali-jemen", "paraphrase", "Tregimi për plakun që priste djalin të kthehej nga Jemeni, ku ishte sëmurë nga malarja", "1981-03-17", 15),
    ("prizren-drejtore", "paraphrase", "Shaka se pse në Prizren asnjë grua nuk është drejtoreshë", "1981-02-14", 19),
    ("arcarovi-lulet", "entity", "Arçarovi propozon që banorët të mbjellin trëndafila në oborr", "1981-03-01", 11),
    ("familjarizmi-kuadrot", "event", "Familjarizmi dhe keqpërdorimet në politikën e kuadrove si shkak i pakënaqësisë pas demonstratave", "1981-05-24", 7),
]


def main():
    items = [{"id": i, "question": q, "type": t, "answers": [{"issue_date": d, "page": p}]}
             for i, t, q, d, p in Q]
    path = Path(__file__).with_name("golden-1981.json")
    path.write_text(json.dumps(items, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(items)} questions -> {path}")


if __name__ == "__main__":
    main()
