
import json
import shutil
import statistics
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # o validacao_cruzada_detector.py fica na mesma pasta
import validacao_cruzada_detector as vc  # noqa: E402

vc.TRABALHO = vc.BASE / 'trabalho' / 'dados_novos'
vc.TRAVA = vc.BASE / 'trabalho' / 'dados_novos_em_execucao.json'
vc.SAIDA = vc.BASE / 'resultados' / 'detector_dados_novos'
vc.RESUMO = vc.BASE / 'resultados' / 'detector_dados_novos_resumo'

ZIP_NOVOS = vc.BASE / 'Dataset' / 'dados_novos_lotes_1_e_2.zip'
SHA1_ZIP_NOVOS = 'e9e9b8b36e7c00af5974e55a8dc3dbac9e1be3dd'
QUADROS_NOVOS = {
    'africa_sul_gqeberha': 90, 'australia_adelaide': 46, 'bucs_2026': 45, 'budapeste': 11, 'canada_victoria': 45,
    'dakar': 45, 'eua_indianapolis': 45, 'gb_londres': 39, 'irlanda_2023': 46, 'japao_toquio': 88,
    'jose_finkel_2026': 46, 'kazan': 7, 'melbourne_curta': 45, 'mundial_junior': 3, 'ncaa_d1': 27,
    'ncaa_d1_masc_2026': 14, 'ncaa_d3': 45, 'nova_zelandia': 43, 'nova_zelandia_curta': 45, 'otopeni_curta': 32,
    'panam_junior_2025': 34, 'roma_2022': 45,
}
CAIXAS_NOVAS = 3155
FORA_DO_TREINO = {4: {'gb_londres'}, 5: {'gb_londres'}}   # mesma piscina de um grupo do teste
REPETICOES = 9
DISCO_MINIMO_GB = 25

# a validação cruzada de 16/11/2026, mesmas dobras e mesmo teste, só com o conjunto antigo
ANTES = {1: 0.732, 2: 0.556, 3: 0.735, 4: 0.747, 5: 0.733}
ANTES_MAP50_95 = {1: 0.283, 2: 0.206, 3: 0.291, 4: 0.244, 5: 0.258}
ANTES_MEDIA, ANTES_MEDIA_MAP50_95 = 0.700, 0.256   # médias de 16/11/2026, calculadas antes do arredondamento


def le_lista(caminho):
    return [l for l in Path(caminho).read_text(encoding='utf-8').splitlines() if l.strip()]


def confere_zip_novos():
    if not ZIP_NOVOS.exists():
        vc.para(f'não achei os dados novos em {ZIP_NOVOS}. Baixe o dados_novos_lotes_1_e_2.zip do Drive para a '
                f'pasta {ZIP_NOVOS.parent}')
    sha = vc.sha1(ZIP_NOVOS)
    if sha != SHA1_ZIP_NOVOS:
        vc.para(f'o {ZIP_NOVOS.name} está diferente do esperado (SHA-1 {sha}); o download pode ter sido cortado. '
                'Apague o arquivo e baixe de novo.')
    vc.log(f'OK  dados novos: {ZIP_NOVOS.name}')
    livre = shutil.disk_usage(vc.BASE).free / 1e9
    if livre < DISCO_MINIMO_GB and not (vc.TRABALHO / 'novos_preparado.json').exists():
        vc.para(f'há só {livre:.1f} GB livres no disco; com os dados novos são precisos uns {DISCO_MINIMO_GB} GB '
                '(o cache das imagens cresce). Libere espaço e rode de novo.')
    return sha


def prepara_novos():
    """Copia os quadros novos para a pasta de trabalho, com 9 repetições cada, e escreve as listas das dobras."""
    marca = vc.TRABALHO / 'novos_preparado.json'
    if marca.exists():
        info = json.loads(marca.read_text(encoding='utf-8'))
        vc.log(f"OK  dados novos já preparados ({info['quadros']} quadros, {info['caixas']} caixas)")
        return info
    vc.log('Preparando os dados novos (1 a 3 minutos)...')
    pasta = vc.TRABALHO / 'novos'
    if pasta.exists():
        shutil.rmtree(pasta)
    (pasta / 'images').mkdir(parents=True)
    (pasta / 'labels').mkdir()
    por_grupo, caixas = {}, 0
    with zipfile.ZipFile(ZIP_NOVOS) as z:
        nomes = z.namelist()
        for n in sorted(x for x in nomes if '/images/' in x and not x.endswith('/')):
            grupo, _, arq = n.split('/')
            stem = Path(arq).stem
            rotulo = z.read(f'{grupo}/labels/{stem}.txt').decode('utf-8')
            caixas += len([l for l in rotulo.splitlines() if l.strip()])
            dados = z.read(n)
            imgs = por_grupo.setdefault(grupo, [])
            for k in range(REPETICOES):
                destino = pasta / 'images' / f'novo_{stem}_copia{k + 1}{Path(arq).suffix}'
                destino.write_bytes(dados)
                (pasta / 'labels' / f'novo_{stem}_copia{k + 1}.txt').write_text(rotulo, encoding='utf-8')
                imgs.append(str(destino))
    quadros = {g: len(v) // REPETICOES for g, v in por_grupo.items()}
    if quadros != QUADROS_NOVOS or caixas != CAIXAS_NOVAS:
        vc.para(f'os dados novos não são os esperados: {quadros}, {caixas} caixas')

    info_antigo = json.loads((vc.TRABALHO / 'preparado.json').read_text(encoding='utf-8'))
    listas = vc.TRABALHO / 'listas'
    dobras = {}
    for k in vc.DOBRAS:
        antigo = le_lista(listas / f'dobra_{k}_treino.txt')
        fora = FORA_DO_TREINO.get(k, set())
        novos = [im for g, v in sorted(por_grupo.items()) if g not in fora for im in v]
        treino = antigo + novos
        teste = le_lista(listas / f'dobra_{k}_teste.txt')
        if {vc.quadro(im) for im in treino} & {vc.quadro(im) for im in teste} or any('novo_' in Path(t).name for t in teste):
            vc.para(f'dobra {k}: há quadro no treino e no teste')
        if Counter(Counter(vc.quadro(im) for im in novos).values()) != Counter({REPETICOES: len(novos) // REPETICOES}):
            vc.para(f'dobra {k}: algum quadro novo não tem {REPETICOES} imagens')
        lt = listas / f'novos_dobra_{k}_treino.txt'
        lt.write_text('\n'.join(treino) + '\n', encoding='utf-8')
        y = listas / f'novos_dobra_{k}.yaml'
        y.write_text(vc.yaml.safe_dump({'train': str(lt), 'val': str(listas / f'dobra_{k}_validacao_dentro_do_treino.txt'),
                                        'test': str(listas / f'dobra_{k}_teste.txt'), 'nc': 1, 'names': ['swimmer']},
                                       sort_keys=False), encoding='utf-8')
        q_antigos = info_antigo['dobras'][str(k)]['quadros_treino']
        dobras[str(k)] = {'yaml': str(y), 'imagens_treino': len(treino), 'quadros_antigos': q_antigos,
                          'quadros_novos': len(novos) // REPETICOES, 'grupos_novos_fora': sorted(fora)}
        vc.log(f'Dobra {k}: treino com {q_antigos} quadros antigos e {len(novos) // REPETICOES} novos '
               f'({len(treino)} imagens); teste igual ao da validação cruzada')
    info = {'preparado_em': vc.agora(), 'quadros': sum(quadros.values()), 'caixas': caixas,
            'quadros_por_grupo': quadros, 'repeticoes': REPETICOES, 'fora_do_treino': {str(k): sorted(v) for k, v in FORA_DO_TREINO.items()},
            'dobras': dobras}
    vc.grava_json(vc.RESUMO / 'dobras_com_dados_novos.json', info)
    vc.grava_json(marca, info)
    vc.log(f"OK  dados novos preparados: {info['quadros']} quadros, {caixas} caixas, {len(quadros)} competições")
    return info


def treina(k, d, device, pesos):
    nome = f'dobra_{k}'
    run = vc.SAIDA / nome
    last = run / 'weights' / 'last.pt'
    vc.confere_receita(run)
    estado = vc.estado_do_treino(last)
    if estado == 'CORROMPIDO':
        run.rename(vc.SAIDA / f'{nome}_interrompida_{time.strftime("%Y%m%d_%H%M%S")}')
        estado = 'NOVO'
    vc.log(f"Dobra {k} de {len(vc.DOBRAS)}: treino com {d['imagens_treino']} imagens. Estado: {estado}")
    if estado == 'RETOMAR':
        vc.YOLO(str(last)).train(resume=True)
    elif estado == 'NOVO':
        vc.YOLO(pesos).train(
            data=d['yaml'], epochs=vc.EPOCAS, imgsz=vc.IMGSZ, batch=vc.BATCH, device=device, workers=vc.WORKERS,
            project=str(vc.SAIDA), name=nome, exist_ok=True, patience=0, cos_lr=True,
            close_mosaic=10, cache='disk', amp=True, plots=True, seed=42, fraction=vc.FRACAO,
        )
    if vc.estado_do_treino(last) != 'CONCLUIDO':
        vc.para(f'o treino da {nome} não terminou (pesos em {last})')
    return last, estado


def avalia(k, d, info_antigo, last, device):
    arquivo = vc.SAIDA / f'dobra_{k}' / 'avaliacao.json'
    if arquivo.exists():
        return json.loads(arquivo.read_text(encoding='utf-8'))
    a = info_antigo['dobras'][str(k)]
    vc.log(f'Dobra {k}: avaliando no teste ({a["imagens_teste"]} imagens)')
    res = {'dobra': k, 'grupos_no_teste': a['grupos_no_teste'], 'quadros_antigos': d['quadros_antigos'],
           'quadros_novos': d['quadros_novos'], 'pesos': str(last), 'sha1_pesos': vc.sha1(last),
           'teste': {'imagens': a['imagens_teste'], 'caixas': a['caixas_teste'], **vc.avalia(last, a['yaml'], device)},
           'por_grupo': {}}
    for g, dg in a['por_grupo'].items():
        res['por_grupo'][g] = {'imagens': dg['imagens'], 'caixas': dg['caixas'], **vc.avalia(last, dg['yaml'], device)}
    res['avaliado_em'] = vc.agora()
    vc.grava_json(arquivo, res)
    t = res['teste']
    vc.log(f"Dobra {k}: mAP50 {vc.num(t['mAP50'])} (antes {vc.num(ANTES[k])}) | mAP50-95 {vc.num(t['mAP50_95'])} | "
           f"precisão {vc.num(t['precisao'])} | recall {vc.num(t['recall'])}")
    return res


def copia_para_o_resumo(k):
    run = vc.SAIDA / f'dobra_{k}'
    for nome in ('results.csv', 'args.yaml', 'avaliacao.json'):
        if (run / nome).exists():
            shutil.copy(run / nome, vc.RESUMO / f'dobra_{k}_{nome}')


def resumo(resultados):
    linhas = ['Detector com os dados novos' + (' (ENSAIO em CPU, não é medida)' if vc.ENSAIO else ''),
              'Mesmas dobras, teste e receita da validação cruzada; o treino ganha os quadros novos.',
              f'Concluído em {vc.agora()}.', '',
              f"{'Dobra':<6}{'Novos':>6}{'mAP50':>8}{'antes':>8}{'dif.':>8}{'mAP50-95':>10}{'antes':>8}{'Recall':>8}{'Precisão':>10}"]
    for r in resultados:
        k, t = r['dobra'], r['teste']
        linhas.append(f"{k:<6}{r['quadros_novos']:>6}{vc.num(t['mAP50']):>8}{vc.num(ANTES[k]):>8}"
                      f"{f'{t['mAP50'] - ANTES[k]:+.3f}'.replace('.', ','):>8}{vc.num(t['mAP50_95']):>10}{vc.num(ANTES_MAP50_95[k]):>8}"
                      f"{vc.num(t['recall']):>8}{vc.num(t['precisao']):>10}")
    if len(resultados) == len(vc.DOBRAS):
        m = statistics.mean(r['teste']['mAP50'] for r in resultados)
        m2 = statistics.mean(r['teste']['mAP50_95'] for r in resultados)
        linhas.append(f"Média: mAP50 {vc.num(m)} (antes {vc.num(ANTES_MEDIA)}) | "
                      f"mAP50-95 {vc.num(m2)} (antes {vc.num(ANTES_MEDIA_MAP50_95)})")
    linhas += ['', 'Por competição do teste:']
    for r in resultados:
        for g, v in r['por_grupo'].items():
            linhas.append(f"  {g:<24} dobra {r['dobra']}  mAP50 {vc.num(v['mAP50'])}  mAP50-95 {vc.num(v['mAP50_95'])}")
    texto = '\n'.join(linhas) + '\n'
    vc.grava_json(vc.RESUMO / 'resultado_dados_novos.json', {'resultados': resultados, 'antes': ANTES,
                                                             'antes_map50_95': ANTES_MAP50_95, 'receita': vc.receita(),
                                                             'repeticoes': REPETICOES, 'ensaio': vc.ENSAIO})
    (vc.RESUMO / 'resultado_dados_novos.txt').write_text(texto, encoding='utf-8')
    print('\n' + texto, flush=True)


def main():
    try:
        sys.stdout.reconfigure(errors='replace')
    except (AttributeError, ValueError):
        pass
    if vc.ERRO_IMPORT is not None:
        print(f'ERRO: falta um pacote ({vc.ERRO_IMPORT}). Rode no mesmo prompt em que você abre o Jupyter.', flush=True)
        raise SystemExit(1)
    vc.RESUMO.mkdir(parents=True, exist_ok=True)
    vc.pega_trava()
    try:
        vc.log('Detector com os dados novos (usa as dobras da validação cruzada)')
        device, pesos = vc.confere_ambiente()
        sha_novos = confere_zip_novos()
        amb = json.loads((vc.RESUMO / 'ambiente.json').read_text(encoding='utf-8'))
        amb[-1].update({'sha1_zip_novos': sha_novos, 'sha1_script_dados_novos': vc.sha1(Path(__file__))})
        vc.grava_json(vc.RESUMO / 'ambiente.json', amb)
        info_antigo = vc.prepara()
        info = prepara_novos()
        resultados, duracoes = [], []
        for k in vc.DOBRAS:
            inicio = time.time()
            d = info['dobras'][str(k)]
            last, estado = treina(k, d, device, pesos)
            resultados.append(avalia(k, d, info_antigo, last, device))
            copia_para_o_resumo(k)
            faltam = len(vc.DOBRAS) - k
            if estado != 'CONCLUIDO':
                minutos = (time.time() - inicio) / 60
                if estado == 'NOVO':
                    duracoes.append(minutos)
                previsao = (f' Faltam {faltam}; previsão: cerca de {vc.num(statistics.mean(duracoes) * faltam / 60, 1)} h.'
                            if faltam and duracoes else '')
                vc.log(f'Dobra {k} pronta em {minutos:.0f} min.' + previsao)
        resumo(resultados)
        vc.log(f'Pronto. Suba para o Drive a pasta {vc.RESUMO}')
    finally:
        vc.solta_trava()


if __name__ == '__main__':
    main()
