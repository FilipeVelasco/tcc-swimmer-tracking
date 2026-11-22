import json
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # os outros dois scripts ficam na mesma pasta
import treino_com_dados_novos as tdn  # noqa: E402  (ao importar, aponta o vc para trabalho\dados_novos)

vc = tdn.vc
vc.TRAVA = vc.BASE / 'trabalho' / 'final_dados_novos_em_execucao.json'
vc.RESUMO = vc.BASE / 'resultados' / 'detector_final_dados_novos_resumo'
NOME = 'yolo11m_640_final_dados_novos'
RUN = vc.BASE / 'resultados' / NOME
QUADROS_ANTIGOS, IMAGENS_ANTIGAS = 467, 467 * vc.COPIAS
QUADROS_NOVOS = sum(tdn.QUADROS_NOVOS.values())                 # 886
IMAGENS_NOVAS = QUADROS_NOVOS * tdn.REPETICOES                  # 7.974
COMPETICOES_ANTIGAS = len(vc.QUADROS_POR_NOME)                  # 14 nomes (11 grupos e o drone)


def monta_listas(info_antigo):
    """Treino = todas as imagens antigas e novas; validação (só para o Ultralytics) = a de dentro do treino."""
    antigas = [str(p) for p in vc.imagens(vc.TRABALHO / 'todas' / 'images')]
    novas = [str(p) for p in vc.imagens(vc.TRABALHO / 'novos' / 'images')]
    listas = vc.TRABALHO / 'listas'
    validacao = sorted({l for k in vc.DOBRAS for l in tdn.le_lista(listas / f'dobra_{k}_validacao_dentro_do_treino.txt')})
    faltam = [p for p in antigas + novas + validacao if not Path(p).exists()]
    problemas = []
    if len(antigas) != IMAGENS_ANTIGAS or len({vc.quadro(p) for p in antigas}) != QUADROS_ANTIGOS:
        problemas.append(f'{len(antigas)} imagens antigas (esperava {IMAGENS_ANTIGAS})')
    if len(novas) != IMAGENS_NOVAS or len({vc.quadro(p) for p in novas}) != QUADROS_NOVOS:
        problemas.append(f'{len(novas)} imagens novas (esperava {IMAGENS_NOVAS})')
    if Counter(Counter(vc.quadro(p) for p in antigas + novas).values()) != Counter({vc.COPIAS: QUADROS_ANTIGOS + QUADROS_NOVOS}):
        problemas.append('algum quadro não tem 9 imagens')
    if not set(validacao) <= set(antigas):
        problemas.append('a validação tem imagem fora do treino')
    if faltam:
        problemas.append(f'{len(faltam)} arquivos sumiram da pasta de trabalho (o primeiro: {faltam[0]})')
    if problemas:
        return None, '; '.join(problemas)
    treino = antigas + novas
    lt = listas / 'final_treino.txt'
    lt.write_text('\n'.join(treino) + '\n', encoding='utf-8')
    lv = listas / 'final_validacao_dentro_do_treino.txt'
    lv.write_text('\n'.join(validacao) + '\n', encoding='utf-8')
    y = listas / 'final.yaml'
    y.write_text(vc.yaml.safe_dump({'train': str(lt), 'val': str(lv), 'nc': 1, 'names': ['swimmer']}, sort_keys=False),
                 encoding='utf-8')
    return {'yaml': str(y), 'imagens_treino': len(treino), 'imagens_antigas': len(antigas), 'imagens_novas': len(novas),
            'imagens_validacao_dentro_do_treino': len(validacao)}, None


def prepara_tudo():
    info_antigo = vc.prepara()
    tdn.prepara_novos()
    listas, problema = monta_listas(info_antigo)
    if problema:
        vc.log(f'AVISO: a pasta de trabalho não está completa ({problema}). Vou preparar os dados de novo (uns 3 minutos).')
        shutil.rmtree(vc.TRABALHO)
        info_antigo = vc.prepara()
        tdn.prepara_novos()
        listas, problema = monta_listas(info_antigo)
        if problema:
            vc.para(f'os dados preparados não são os esperados: {problema}')
    vc.log(f"OK  treino final: {listas['imagens_antigas']} imagens antigas ({QUADROS_ANTIGOS} quadros) e "
           f"{listas['imagens_novas']} novas ({QUADROS_NOVOS} quadros), {listas['imagens_treino']} no total")
    return listas


def treina(listas, device, pesos):
    last = RUN / 'weights' / 'last.pt'
    vc.confere_receita(RUN)
    estado = vc.estado_do_treino(last)
    if estado == 'CORROMPIDO':
        guardada = RUN.with_name(f'{NOME}_interrompida_{vc.time.strftime("%Y%m%d_%H%M%S")}')
        RUN.rename(guardada)
        vc.log(f'AVISO: os pesos estavam corrompidos; a pasta virou {guardada.name} e o treino recomeça.')
        estado = 'NOVO'
    vc.log(f"Treino final: {listas['imagens_treino']} imagens, {vc.EPOCAS} épocas. Estado: {estado}")
    if estado == 'RETOMAR':
        vc.YOLO(str(last)).train(resume=True)
    elif estado == 'NOVO':
        vc.YOLO(pesos).train(
            data=listas['yaml'], epochs=vc.EPOCAS, imgsz=vc.IMGSZ, batch=vc.BATCH, device=device, workers=vc.WORKERS,
            project=str(RUN.parent), name=NOME, exist_ok=True, patience=0, cos_lr=True,
            close_mosaic=10, cache='disk', amp=True, plots=True, seed=42, fraction=vc.FRACAO,
        )
    if vc.estado_do_treino(last) != 'CONCLUIDO':
        vc.para(f'o treino final não terminou (pesos em {last})')
    return last


def entrega(listas, last):
    final = RUN / 'weights' / 'modelo_final.pt'
    shutil.copy(last, final)
    info = {
        'modelo_final': str(final), 'sha1_modelo_final': vc.sha1(final), 'concluido_em': vc.agora(),
        'pesos_iniciais': vc.PESOS_INICIAIS, 'imgsz': vc.IMGSZ, 'epocas': vc.EPOCAS,
        'imagens_no_treino': listas['imagens_treino'], 'imagens_antigas': listas['imagens_antigas'],
        'imagens_novas': listas['imagens_novas'], 'quadros_distintos': QUADROS_ANTIGOS + QUADROS_NOVOS,
        'quadros_antigos': QUADROS_ANTIGOS, 'quadros_novos': QUADROS_NOVOS,
        'competicoes_antigas': COMPETICOES_ANTIGAS, 'competicoes_novas': len(tdn.QUADROS_NOVOS),
        'receita': vc.receita(), 'ensaio': vc.ENSAIO,
        'aviso': 'Sem nota de teste: todas as imagens entraram no treino. A validação exibida durante o treino '
                 'está dentro do treino. A nota com os dados novos é a das 5 dobras de 19/11/2026.',
    }
    (RUN / 'como_foi_treinado.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    for nome in ('results.csv', 'args.yaml', 'como_foi_treinado.json'):
        shutil.copy(RUN / nome, vc.RESUMO / nome)
    shutil.copy(final, vc.RESUMO / 'modelo_final.pt')
    if vc.sha1(vc.RESUMO / 'modelo_final.pt') != info['sha1_modelo_final']:
        vc.para('a cópia do modelo_final.pt para a pasta do resumo saiu diferente; rode o mesmo comando de novo')
    return info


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
        vc.log('Modelo final do detector com os dados novos' + (' (ENSAIO em CPU, não é medida)' if vc.ENSAIO else ''))
        device, pesos = vc.confere_ambiente()
        sha_novos = tdn.confere_zip_novos()
        amb = json.loads((vc.RESUMO / 'ambiente.json').read_text(encoding='utf-8'))
        amb[-1].update({'sha1_zip_novos': sha_novos, 'sha1_script_dados_novos': vc.sha1(Path(tdn.__file__)),
                        'sha1_script_final': vc.sha1(Path(__file__))})
        vc.grava_json(vc.RESUMO / 'ambiente.json', amb)
        listas = prepara_tudo()
        last = treina(listas, device, pesos)
        info = entrega(listas, last)
        vc.log(f"OK  modelo final: {info['sha1_modelo_final'][:8]} ({info['quadros_distintos']} quadros, "
               f"{info['imagens_no_treino']} imagens, {vc.EPOCAS} épocas)")
        vc.log(f'Pronto. Suba para o Drive a pasta {vc.RESUMO}')
    finally:
        vc.solta_trava()


if __name__ == '__main__':
    main()
