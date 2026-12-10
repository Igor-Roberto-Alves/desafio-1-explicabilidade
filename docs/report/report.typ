// Versão PDF do REPORT.md, para quem preferir ler impresso.
// Compilar a partir da raiz do projeto:  make docs
// O pacote cmarker é baixado pelo Typst na primeira compilação e fica em cache.
#import "@preview/cmarker:0.1.6"
#set document(title: "Explicabilidade de risco de crédito · relatório")
#set page(paper: "a4", margin: 2cm)
#set text(size: 10pt, lang: "pt")
#show table: set text(size: 9pt)
#cmarker.render(read("../../REPORT.md"))
