package ai.feanorlabs.kirinki

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import java.text.Normalizer

class Core12LanguageIdentifierTest {

    private val identifier = Core12LanguageIdentifier()

    @Test
    fun testAll12CoreLanguagesDetectedAccurately() {
        val samples: List<Pair<Core12Language, List<String>>> = listOf(
            Core12Language.EN to listOf(
                "The meeting starts at ten thirty in conference room B.",
                "We should review the pull request before deploying tomorrow morning.",
                "I'm not sure whether they've finished testing the new keyboard.",
            ),
            Core12Language.ES to listOf(
                "La reunión empieza mañana por la mañana en la oficina principal.",
                "Necesito revisar el informe antes de enviarlo por correo electrónico.",
                "¿Puedes confirmar si todos los documentos están listos para hoy?",
            ),
            Core12Language.FR to listOf(
                "Bonjour, nous devons préparer le rapport pour la réunion de demain.",
                "L'université d'Uppsala a publié un nouveau rapport cette semaine.",
                "C'est très important de vérifier les résultats avant le déploiement.",
            ),
            Core12Language.DE to listOf(
                "Wir müssen die neue Version heute Nachmittag auf dem Server testen.",
                "Die Besprechung beginnt um zehn Uhr dreißig im Konferenzraum.",
                "Ich habe die Änderungen bereits geprüft und alles funktioniert gut.",
            ),
            Core12Language.IT to listOf(
                "Dobbiamo aggiornare il sistema prima della riunione di domani mattina.",
                "Grazie mille per aver controllato tutti i dettagli del progetto.",
                "Non sono sicuro che questo documento sia già stato approvato.",
            ),
            Core12Language.PT to listOf(
                "Precisamos atualizar o sistema antes da reunião de amanhã cedo.",
                "Você pode confirmar se as alterações já estão prontas para produção?",
                "Muito obrigado pela ajuda com a organização dos documentos hoje.",
            ),
            Core12Language.PL to listOf(
                "Musimy dzisiaj sprawdzić ten raport przed spotkaniem z zespołem.",
                "Dziękuję bardzo za szybką odpowiedź i pomoc w przygotowaniu prezentacji.",
                "Nie jestem pewien czy wszystkie testy zostały już uruchomione.",
            ),
            Core12Language.ZH to listOf(
                "今天天气非常好，我们下午去公园散步吧。",
                "明天的会议改到上午十点半在三楼会议室进行。",
                "请帮我确认一下最新版本的测试结果。",
            ),
            Core12Language.JA to listOf(
                "明日の会議は午前十時半から会議室で始まります。",
                "新しいバージョンのテストが完了しましたのでご確認ください。",
                "今日はとても良い天気ですね。",
            ),
            Core12Language.KO to listOf(
                "내일 회의는 오전 열 시 삼십 분에 회의실에서 시작합니다.",
                "새로운 버전 테스트 결과를 오늘 오후까지 공유해 주세요.",
                "도움 주셔서 정말 감사합니다.",
            ),
            Core12Language.AR to listOf(
                "يبدأ الاجتماع غدا في الساعة العاشرة والنصف صباحا في القاعة الرئيسية.",
                "يرجى مراجعة التقرير النهائي قبل إرساله إلى الفريق اليوم.",
                "شكرا جزيلا على مساعدتكم في إنجاز هذا المشروع.",
            ),
            Core12Language.VI to listOf(
                "Cuộc họp ngày mai sẽ bắt đầu lúc mười giờ ba mươi tại phòng họp chính.",
                "Cảm ơn bạn rất nhiều vì đã kiểm tra báo cáo này hôm nay.",
                "Chúng tôi cần hoàn thành bản cập nhật trước cuối tuần.",
            ),
        )

        for ((expectedLang, utterances) in samples) {
            for (utterance in utterances) {
                assertEquals(
                    "Failed to identify ${expectedLang.code} for: $utterance",
                    expectedLang,
                    identifier.identify(utterance),
                )
            }
        }
    }

    @Test
    fun testDecomposedNfdVietnameseAndEuropeanDiacritics() {
        val viNfd = Normalizer.normalize("Cảm ơn bạn đã gửi báo cáo hôm nay.", Normalizer.Form.NFD)
        assertEquals(Core12Language.VI, identifier.identify(viNfd))

        val plNfd = Normalizer.normalize("Dziękuję za sprawdzenie dokumentów.", Normalizer.Form.NFD)
        assertEquals(Core12Language.PL, identifier.identify(plNfd))

        val ptNfd = Normalizer.normalize("Não podemos esquecer a apresentação amanhã.", Normalizer.Form.NFD)
        assertEquals(Core12Language.PT, identifier.identify(ptNfd))
    }

    @Test
    fun testMixedTechnicalLoanwordsDoNotMisclassify() {
        assertEquals(
            Core12Language.DE,
            identifier.identify("Ich habe die API und den JSON Parser gestern getestet."),
        )
        assertEquals(
            Core12Language.ES,
            identifier.identify("Vamos a revisar el pull request antes de hacer deploy hoy."),
        )
        assertEquals(
            Core12Language.FR,
            identifier.identify("On va déployer le build Android sur le serveur demain."),
        )
        assertEquals(
            Core12Language.JA,
            identifier.identify("AndroidのSDKビルドを確認してください。"),
        )
        assertEquals(
            Core12Language.KO,
            identifier.identify("Android SDK 빌드를 확인해 주세요."),
        )
    }

    @Test
    fun testRealFleursKirinkiGlobalTranscripts() {
        val fleursCases: List<Pair<Core12Language, String>> = listOf(
            Core12Language.EN to "Congress began funding the Obscenity Initiative in fiscal 2005 and specified that the FBI must devote 10 agents to adult pornography.",
            Core12Language.ES to "Agite ambos polvos secos juntos y, después de hacerlo con las manos higienizadas y húmedas, exprímalos para formar una bola.",
            Core12Language.FR to "Depuis la fondation de l'Asuncion en 1537, le Paraguay a réussi à conserver une grande partie de son caractère et de son identité autochtone.",
            Core12Language.DE to "Am späten Sonntag kündigte der Präsident der Vereinigten Staaten Donald Trump in einer durch den Pressesekretär verlesenen Erklärung an, dass die US-Truppen Syrien verlassen würden.",
            Core12Language.ZH to "很多人认为他们并非恐龙,因为他们有羽毛会飞。",
            // Mixed Latin proper noun inside Chinese Chunk 1 (5s keyboard boundary)
            Core12Language.ZH to "29岁的Mala Balas Balamanian's医生在俄亥俄州星星那提示",
            Core12Language.JA to "ロスB数が小さいほど、磁気判定に関して星の活性が低下するわけです。",
            Core12Language.KO to "에어로 스미스는 투어 콘서트에 남아 있는 공연들을 취소했다.",
            Core12Language.AR to "لا تجعل القماش يصبح ساخنا أو أكثر من اللازم، مما قد يؤدي إلى انكماشه أو احتراقه في أسوأ الحالات.",
            Core12Language.VI to "Mọi danh từ kế bên từ si dành cho bạn luôn bắt đầu bằng một chữ viết hoa ngay cả khi ở giữa câu.",
        )
        for ((expected, text) in fleursCases) {
            assertEquals("FLEURS mismatch for ${expected.code}: $text", expected, identifier.identify(text))
        }
    }

    @Test
    fun testShortAndNonLinguisticInputsReturnNull() {
        assertNull(identifier.identify(""))
        assertNull(identifier.identify("   "))
        assertNull(identifier.identify("a"))
        assertNull(identifier.identify("12345 67890"))
        assertNull(identifier.identify("... !!! ???"))
    }

    @Test
    fun testBcp47MlKitAdapterMapping() {
        val fakeTags = mapOf(
            "hello world" to "en-US",
            "hola mundo" to "es-419",
            "olá mundo" to "pt-BR",
            "你好世界" to "zh-Hans",
            "繁體中文" to "zh-Hant",
            "مرحبا" to "ar-EG",
            "unknown" to "und",
            "hej världen" to "sv",
        )
        val adapter = Bcp47LanguageIdentifier { fakeTags[it] }
        assertEquals(Core12Language.EN, adapter.identify("hello world"))
        assertEquals(Core12Language.ES, adapter.identify("hola mundo"))
        assertEquals(Core12Language.PT, adapter.identify("olá mundo"))
        assertEquals(Core12Language.ZH, adapter.identify("你好世界"))
        assertEquals(Core12Language.ZH, adapter.identify("繁體中文"))
        assertEquals(Core12Language.AR, adapter.identify("مرحبا"))
        assertNull(adapter.identify("unknown"))
        assertNull(adapter.identify("hej världen"))
    }
}
