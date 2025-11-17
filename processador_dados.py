# processador_dados.py (vFinal - Completo e Documentado)
# -----------------------------------------------------------------------------
# AUTOR: Equipe da Univesp Projeto Integrador VI
# VERSÃO: 1 (Final Consolidada)
# OBJETIVO: Este script implementa um pipeline de Extração, Transformação e Carga (ETL)
# para processar dados brutos dos sistemas da FITO, transformando-os em um
# Data Asset modelado (Star Schema), anonimizado e pronto para análise de BI.
# -----------------------------------------------------------------------------

# --- 1. Importação de Bibliotecas ---
import pandas as pd
import numpy as np
from scipy.stats import beta
from datetime import datetime
import json
import time
import re
import os
import logging
import unicodedata
from geopy.geocoders import Nominatim
from geopy.distance import geodesic

# --- 2. CONFIGURAÇÕES GLOBAIS E CONSTANTES ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

METADATA = {
    'versao_dataset': 'v1_final',
    'autor': 'Equipe da Univesp Projeto Integrador VI',
}
FITO_COORDS = (-23.5209, -46.7909)
ANO_ATUAL = 2025
ULTIMO_TRIMESTRE_LETIVO = 3
CACHE_ENDERECOS_PATH = 'cache_enderecos.csv'
SKIP_GEOCODING = os.environ.get("SKIP_GEOCODING") == "1"

# --- 3. FUNÇÕES AUXILIARES ---

def carregar_cache(path):
    """
    Carrega o cache de geocodificação de um arquivo CSV, se existir.
    Otimiza a performance evitando chamadas repetidas à API.
    """
    if not os.path.exists(path):
        logging.warning(f"Arquivo de cache '{path}' não encontrado. Um novo será criado.")
        return {}
    df_cache = pd.read_csv(path).set_index('endereco')
    cache_dict = df_cache.to_dict(orient='index')
    logging.info(f"Cache de geocodificação carregado com {len(cache_dict)} endereços.")
    return cache_dict

def salvar_cache(cache, path):
    """Salva o dicionário de cache de geocodificação em um arquivo CSV."""
    df_cache = pd.DataFrame.from_dict(cache, orient='index')
    df_cache.index.name = 'endereco'
    df_cache.to_csv(path)
    logging.info(f"Cache de geocodificação salvo com {len(df_cache)} endereços.")

def normalize_column_names(df):
    """Padroniza nomes de colunas para snake_case, sem acentos e sublinhados duplos."""
    new_cols = []
    for col in df.columns:
        c = unicodedata.normalize('NFKD', col).encode('ascii', 'ignore').decode('utf-8')
        c = c.lower().replace(' ', '_')
        c = re.sub(r'[^a-z0-9_]+', '', c)
        c = re.sub(r'_+', '_', c)
        new_cols.append(c)
    df.columns = new_cols
    return df

# --- 4. ETAPAS DO PIPELINE DE ETL ---

def ler_e_limpar_dados(pasta_brutos):
    """ETAPA 1: Lê, limpa, padroniza e valida os dados brutos de entrada."""
    logging.info("ETAPA 1: Lendo, limpando e validando dados brutos...")
    start_time = time.perf_counter()
    
    path_mat = os.path.join(pasta_brutos, 'matriculas_pre_processados.csv')
    path_acad = os.path.join(pasta_brutos, 'academico_pre_processados.csv')
    path_fin = os.path.join(pasta_brutos, 'financeiro_pre_processados.csv')
    
    try:
        df_mat = pd.read_csv(path_mat); df_acad = pd.read_csv(path_acad); df_fin = pd.read_csv(path_fin)
    except FileNotFoundError as e:
        logging.error(f"Arquivo não encontrado - {e}. Execute o 'gerador_bruto_massa.py' primeiro.")
        return None, None, None

    df_mat = normalize_column_names(df_mat); df_acad = normalize_column_names(df_acad); df_fin = normalize_column_names(df_fin)
    
    colunas_mat_obrigatorias = ['ra', 'cpf_responsavel', 'curso', 'anoingresso', 'endereco']
    assert all(c in df_mat.columns for c in colunas_mat_obrigatorias), "Schema do arquivo de matrículas está inválido."
    
    for df in [df_mat, df_fin]:
        df['cpf_responsavel'] = pd.to_numeric(df['cpf_responsavel'].astype(str).str.replace(r'\D', '', regex=True), errors='coerce')
        df.dropna(subset=['cpf_responsavel'], inplace=True)
        df['cpf_responsavel'] = df['cpf_responsavel'].astype(np.int64)

    for df_data, col_data in [(df_acad, 'data'), (df_fin, 'data_vencimento'), (df_fin, 'data_pagamento')]:
        df_data[col_data] = pd.to_datetime(df_data[col_data], format='%d/%m/%Y', errors='coerce')

    df_acad['nota'] = pd.to_numeric(df_acad['nota'].astype(str).str.replace(',', '.'), errors='coerce')
    df_acad['presenca'] = pd.to_numeric(df_acad['presenca'], errors='coerce')

    df_acad.dropna(subset=['data', 'nota', 'presenca'], inplace=True)
    df_acad = df_acad[df_acad['nota'].between(0, 10)].copy()
    df_acad = df_acad[df_acad['presenca'].between(0, 100)].copy()
    
    df_mat['curso'] = df_mat['curso'].replace({'info': 'Técnico em Informática', 'adm': 'Técnico em Administração', 'ensino_medio': 'Ensino Médio'})
    
    logging.info(f" -> Limpeza e validação concluídas. (Duração: {time.perf_counter() - start_time:.2f} segundos)\n")
    return df_mat, df_acad, df_fin

def transformar_e_enriquecer(df_mat, df_acad, df_fin):
    """ETAPA 2: Agrega dados, unifica fontes e deriva KPIs como o status do aluno."""
    logging.info("ETAPA 2: Transformando, enriquecendo e derivando KPIs...")
    start_time = time.perf_counter()
    
    df_acad['ano_ref'] = df_acad['data'].dt.year
    df_acad['trimestre'] = df_acad['data'].dt.quarter
    df_acad_agg = df_acad.groupby(['ra', 'ano_ref', 'trimestre']).agg(
        media_geral_trimestral=('nota', 'mean'),
        percentual_frequencia=('presenca', 'mean')
    ).reset_index()

    subset_dedup = ['cpf_responsavel', 'data_vencimento', 'valor_pago']
    df_fin_unico = df_fin.drop_duplicates(subset=[col for col in subset_dedup if col in df_fin.columns])
    df_financeiro_full = pd.merge(df_mat, df_fin_unico, on='cpf_responsavel', how='left')
    
    logging.info(" -> Derivando status de evasão com lógica de 3 trimestres...")
    ultimo_registro = df_acad.groupby('ra').agg(
        ultimo_ano_ativo=('ano_ref', 'max'),
        ultimo_trimestre_ativo=('trimestre', 'max')
    ).reset_index()
    df_dim_alunos = pd.merge(df_mat, ultimo_registro, on='ra', how='left')
    
    df_dim_alunos['status'] = 'Ativo'
    df_dim_alunos.loc[df_dim_alunos['ultimo_ano_ativo'] < ANO_ATUAL, 'status'] = 'Evadido'
    df_dim_alunos.loc[(df_dim_alunos['ultimo_ano_ativo'] == ANO_ATUAL) & (df_dim_alunos['ultimo_trimestre_ativo'] < ULTIMO_TRIMESTRE_LETIVO), 'status'] = 'Evadido'
    
    serie_concluida = df_dim_alunos['ultimo_ano_ativo'] - df_dim_alunos['anoingresso']
    df_dim_alunos.loc[(df_dim_alunos['status'] == 'Evadido') & (serie_concluida >= 2), 'status'] = 'Formado'

    df_dim_alunos['anos_cursados'] = (df_dim_alunos['ultimo_ano_ativo'] - df_dim_alunos['anoingresso'] + 1).fillna(0).astype(int)
    evadidos_mask = df_dim_alunos['status'] == 'Evadido'
    df_dim_alunos['ano_saida'] = np.nan; df_dim_alunos['serie_evasao'] = np.nan
    serie_evasao_calc = (df_dim_alunos.loc[evadidos_mask, 'anos_cursados'] + (df_dim_alunos.loc[evadidos_mask, 'ultimo_trimestre_ativo'] / ULTIMO_TRIMESTRE_LETIVO))
    df_dim_alunos.loc[evadidos_mask, 'serie_evasao'] = serie_evasao_calc.round(2)
    
    variabilidade = df_acad.groupby('ra')['nota'].std().rename('variabilidade_notas').fillna(0)
    df_dim_alunos = pd.merge(df_dim_alunos, variabilidade, on='ra', how='left')

    logging.info(f" -> Transformação concluída. (Duração: {time.perf_counter() - start_time:.2f} segundos)\n")
    return df_financeiro_full, df_acad_agg, df_dim_alunos

def modelar_e_exportar(df_financeiro_full, df_acad_agg, df_dim_alunos_enriquecida):
    """
    ETAPA 3: Constrói o modelo dimensional, aplica geocodificação, calcula KPIs finais
    (incluindo o Modelo 2+4 com Normalização + Beta Distribution) e exporta os ativos em Parquet.
    """
    logging.info("ETAPA 3: Modelando e exportando ativos de dados finais...")
    start_time = time.perf_counter()

    # =====================================================
    # BASE DA DIMENSÃO ALUNO
    # =====================================================
    df_dim_alunos = df_dim_alunos_enriquecida.copy()
    df_dim_alunos['aluno_id'] = df_dim_alunos['ra'].astype('category').cat.codes + 1001

    df_dim_alunos['fator_curso'] = df_dim_alunos['curso'].map({
        'Ensino Médio': 1.0,
        'Técnico em Administração': 1.3,
        'Técnico em Informática': 1.5,
    }).fillna(1.0)

    # =====================================================
    # GEOCODIFICAÇÃO / DISTÂNCIA / BAIRRO
    # =====================================================
    if SKIP_GEOCODING:
        df_dim_alunos['distancia_km'], df_dim_alunos['bairro'] = np.nan, None
    else:
        geolocator = Nominatim(user_agent="fito_pi_project_v13_final")
        cache_geo = carregar_cache(CACHE_ENDERECOS_PATH)

        def aplica_geo(endereco):
            if endereco in cache_geo:
                return cache_geo[endereco]['distancia_km'], cache_geo[endereco]['bairro']
            try:
                location = geolocator.geocode(endereco, timeout=10, addressdetails=True)
                if not location:
                    dist, bairro = None, None
                else:
                    dist = round(geodesic(FITO_COORDS, (location.latitude, location.longitude)).km, 2)
                    address = location.raw.get('address', {})
                    bairro = address.get('suburb') or address.get('neighbourhood')
                cache_geo[endereco] = {'distancia_km': dist, 'bairro': bairro}
                time.sleep(1)
                return dist, bairro
            except:
                return None, None

        enderecos_unicos = df_dim_alunos[['endereco']].dropna().drop_duplicates()
        enderecos_unicos[['distancia_km', 'bairro']] = enderecos_unicos['endereco'].apply(
            lambda x: pd.Series(aplica_geo(x))
        )

        salvar_cache(cache_geo, CACHE_ENDERECOS_PATH)
        df_dim_alunos = df_dim_alunos.merge(enderecos_unicos, on="endereco", how="left")

    # =====================================================
    # PRESENÇA E MÉDIAS HISTÓRICAS
    # =====================================================
    presenca_anual = df_acad_agg.groupby(['ra', 'ano_ref']).agg(
        frequencia_anual=('percentual_frequencia', 'mean')
    ).reset_index()

    df_dim_alunos = df_dim_alunos.merge(
        presenca_anual.rename(columns={'ano_ref': 'ultimo_ano_ativo'}),
        on=['ra', 'ultimo_ano_ativo'],
        how='left'
    )

    desempenho_medio_vida = df_acad_agg.groupby('ra').agg(
        media_vida_notas=('media_geral_trimestral', 'mean'),
        media_vida_frequencia=('percentual_frequencia', 'mean')
    ).reset_index()

    df_dim_alunos = df_dim_alunos.merge(desempenho_medio_vida, on='ra', how='left')

    # =====================================================
    # RISCO GEOGRÁFICO (0–3)
    # =====================================================
    df_dim_alunos['risco_geografico'] = pd.cut(
        df_dim_alunos['distancia_km'],
        bins=[-1, 1.5, 3.5, 8, 500],
        labels=[0, 1, 2, 3]
    ).astype('float').fillna(2).astype(int)

    # =====================================================
    # CONSISTÊNCIA (variabilidade)
    # =====================================================
    df_dim_alunos['consistencia_academica'] = pd.cut(
        df_dim_alunos['variabilidade_notas'],
        bins=[-1, 0.8, 1.8, 10],
        labels=[2, 1, 0]
    ).cat.codes.fillna(1)

    # =====================================================
    # ÚLTIMO DESEMPENHO TRIMESTRAL
    # =====================================================
    ultimo_desempenho = (
        df_acad_agg.sort_values(['ano_ref', 'trimestre'])
        .groupby('ra')
        .last()
        .rename(columns={
            'media_geral_trimestral': 'ultima_media_trimestral',
            'percentual_frequencia': 'ultimo_percentual_frequencia'
        })
    )
    df_dim_alunos = df_dim_alunos.merge(ultimo_desempenho, on='ra', how='left')

    # =====================================================
    # PREPARAÇÃO DE DADOS DO FINANCEIRO
    # =====================================================
    if 'observacoes' not in df_financeiro_full.columns:
        df_financeiro_full['observacoes'] = ''

    if 'valor_mensal' not in df_financeiro_full.columns:
        mensalidades = df_financeiro_full[['ra']].drop_duplicates().assign(
            valor_mensal=lambda x: np.random.uniform(1000, 1200, len(x))
        )
        df_financeiro_full = df_financeiro_full.merge(mensalidades, on='ra', how='left')

    df_financeiro_full['dias_atraso'] = (
        df_financeiro_full['data_pagamento'] - df_financeiro_full['data_vencimento']
    ).dt.days.clip(lower=0).fillna(0).astype(int)

    comportamento_financeiro = (
        df_financeiro_full[df_financeiro_full['dias_atraso'] > 0]
        .groupby('ra')
        .agg(
            meses_em_atraso=('data_vencimento', 'count'),
            media_dias_atraso=('dias_atraso', 'mean')
        )
        .reset_index()
    )

    df_dim_alunos = df_dim_alunos.merge(comportamento_financeiro, on='ra', how='left')
    df_dim_alunos[['meses_em_atraso', 'media_dias_atraso']] = df_dim_alunos[
        ['meses_em_atraso', 'media_dias_atraso']
    ].fillna(0)
    
    # Adiciona a mensalidade do aluno (1000–1200) à dimensão
    df_valores = df_financeiro_full[['ra', 'valor_mensal']].drop_duplicates()
    df_dim_alunos = df_dim_alunos.merge(df_valores, on='ra', how='left')


    # =====================================================
    # MODELO 2+4 — Normalização + Beta Distribution
    # =====================================================

    def norm(x):
        return (x - x.min()) / (x.max() - x.min() + 1e-9)

    def beta_scale(x, a=2, b=5):
        return beta.cdf(x, a, b) * 10

    # Risco Financeiro
    df_dim_alunos['raw_fin_score'] = (
          norm(df_dim_alunos['meses_em_atraso'])
        + norm(df_dim_alunos['media_dias_atraso'])
        + norm(df_dim_alunos['valor_mensal'])
        + norm(df_dim_alunos['risco_geografico'])
    ) / 4

    df_dim_alunos['indice_risco_financeiro'] = beta_scale(
        df_dim_alunos['raw_fin_score'], a=2.2, b=4.8
    )

    # Carga Total
    df_dim_alunos['raw_carga_score'] = (
          norm(7 - df_dim_alunos['media_vida_notas'])
        + norm(df_dim_alunos['risco_geografico'])
        + norm(df_dim_alunos['meses_em_atraso'])
    ) / 3

    df_dim_alunos['indice_carga_total_aluno'] = beta_scale(
        df_dim_alunos['raw_carga_score'], a=2.3, b=4.0
    )

    # Desengajamento
    df_dim_alunos['raw_deseng_score'] = (
          norm(90 - df_dim_alunos['media_vida_frequencia'])
        + norm(df_dim_alunos['variabilidade_notas'])
    ) / 2

    df_dim_alunos['indice_desengajamento'] = beta_scale(
        df_dim_alunos['raw_deseng_score'], a=1.7, b=5.3
    )

    # Remover intermediários
    df_dim_alunos = df_dim_alunos.drop(columns=[
        'raw_fin_score', 'raw_carga_score', 'raw_deseng_score'
    ])

    # =====================================================
    # CONSTRUÇÃO DA DIMENSÃO FINAL
    # =====================================================
    dim_cols = [
        'aluno_id', 'ra', 'curso', 'anoingresso',
        'distancia_km', 'bairro', 'risco_geografico',
        'frequencia_anual', 'fator_curso',
        'valor_mensal', 'status', 'anos_cursados',
        'media_vida_notas', 'media_vida_frequencia',
        'variabilidade_notas', 'consistencia_academica',
        'ultimo_ano_ativo', 'ultimo_trimestre_ativo',
        'ultima_media_trimestral', 'ultimo_percentual_frequencia',
        'meses_em_atraso', 'media_dias_atraso',
        'indice_risco_financeiro', 'indice_carga_total_aluno',
        'indice_desengajamento'
    ]

    df_dim_alunos_final = df_dim_alunos.reindex(columns=dim_cols)

    df_financeiro_full['dias_atraso'] = (
        df_financeiro_full['data_pagamento'] - df_financeiro_full['data_vencimento']
    ).dt.days.fillna(0).astype(int).clip(lower=0)

    conditions = [
        (df_financeiro_full['dias_atraso'] == 0) & (df_financeiro_full['data_pagamento'].notna()),
        (df_financeiro_full['observacoes'].str.contains('renegoci', case=False, na=False)),
        (df_financeiro_full['dias_atraso'] > 0),
        (df_financeiro_full['data_pagamento'].isna())
    ]
    choices = ['Em Dia', 'Renegociado', 'Atrasado', 'Pendente']
    df_financeiro_full['status_pagamento'] = np.select(conditions, choices, default='Indefinido')



    # =====================================================
    # FATO FINANCEIRO E FATO ACADÊMICO
    # =====================================================
    fact_financeiro = df_financeiro_full.merge(
        df_dim_alunos_final[['ra', 'aluno_id']], on='ra'
    )[['aluno_id', 'data_vencimento', 'dias_atraso', 'status_pagamento']]

    fact_academico = df_acad_agg.merge(
        df_dim_alunos_final[['ra', 'aluno_id']], on='ra'
    )[['aluno_id', 'ano_ref', 'trimestre',
       'media_geral_trimestral', 'percentual_frequencia']]

    # =====================================================
    # EXPORTAÇÃO
    # =====================================================
    output_dir = 'dados_modelados'
    os.makedirs(output_dir, exist_ok=True)

    df_dim_alunos_final.to_parquet(f"{output_dir}/dim_alunos.parquet", index=False)
    fact_financeiro.to_parquet(f"{output_dir}/fact_financeiro.parquet", index=False)
    fact_academico.to_parquet(f"{output_dir}/fact_academico.parquet", index=False)

    with open(f"{output_dir}/metadata.json", 'w', encoding='utf-8') as f:
        METADATA['data_geracao'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        json.dump(METADATA, f, ensure_ascii=False, indent=4)

    logging.info(f" -> Modelagem final concluída em {time.perf_counter() - start_time:.2f} segundos.")



# --- 5. ORQUESTRADOR DO PIPELINE ---
if __name__ == "__main__":
    total_start_time = time.perf_counter()
    pasta_dados_brutos = 'Dados_Brutos_LGPD'
    
    logging.info(f"Iniciando pipeline de ETL {METADATA['versao_dataset']} a partir da pasta '{pasta_dados_brutos}'...\n")
    
    result = ler_e_limpar_dados(pasta_dados_brutos)
    if result and all(r is not None for r in result):
        df_mat, df_acad, df_fin = result
        df_financeiro_full, df_acad_agg, df_dim_alunos_base = transformar_e_enriquecer(df_mat, df_acad, df_fin)
        modelar_e_exportar(df_financeiro_full, df_acad_agg, df_dim_alunos_base)

        total_end_time = time.perf_counter()
        logging.info(f"--- RELATÓRIO DE PERFORMANCE ---")
        logging.info(f"Tempo total de execução do pipeline: {(total_end_time - total_start_time):.2f} segundos.")
        logging.info("--------------------------------")
    else:
        logging.error("Pipeline interrompido — dados brutos ausentes ou inválidos na pasta de origem.")