import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.linear_model import LinearRegression

BLUE, BROWN, ORANGE, PAPER = '#18354A', '#795548', '#D98236', '#F7F4EF'
COLORS = [BLUE, ORANGE, BROWN, '#64869A', '#B9A18C', '#E8B37E']
SEED, N = 42, 150
st.set_page_config(page_title='Battery Intelligence', layout='wide', initial_sidebar_state='expanded')
st.markdown('''<style>
.stApp {background:#F7F4EF;color:#18354A} .block-container{max-width:1200px;padding-top:2.5rem;padding-bottom:3rem} 
[data-testid="stSidebar"]{background:#EAE4DC} [data-testid="stMetric"]{background:white;border:1px solid #E4DDD4;border-radius:12px;padding:18px} 
[data-testid="stMetricValue"]{color:#18354A;font-size:1.8rem} h1,h2,h3{color:#18354A;letter-spacing:-.025em} 
[data-testid="stCaptionContainer"]{color:#795548} .stPlotlyChart{background:white;border-radius:12px;padding:6px} 
.kicker{font-size:.75rem;letter-spacing:.16em;color:#795548;font-weight:700;margin-bottom:.5rem} 
.note{background:#fff;border-left:4px solid #D98236;padding:16px 20px;border-radius:6px;margin:12px 0 24px;color:#18354A}
</style>''', unsafe_allow_html=True)

LABELS={'meses':'Antigüedad (meses)','ciclos':'Ciclos equivalentes','temperatura':'Temperatura de carga (°C)','pantalla':'Pantalla (h/día)','salud':'Salud (%)','capacidad_original':'Capacidad original (mAh)','capacidad_actual':'Capacidad actual (mAh)','uso_carga':'Uso durante carga','rapida':'Carga rápida frecuente','cargas_100':'Cargas al 100 %/semana','descargas_10':'Descargas bajo 10 %/semana','brecha':'Diferencia respecto a referencia (pp)'}
FEATURES=['meses','ciclos','temperatura','pantalla','cargas_100','descargas_10','salud']

@st.cache_data
def generar():
    rng=np.random.default_rng(SEED)
    meses=rng.integers(3,37,N)
    pantalla=np.clip(rng.normal(5.5,1.7,N),1,11)
    uso=rng.choice(['Sí','No'],N,p=[.45,.55])
    rapida=rng.choice(['Sí','No'],N,p=[.55,.45])
    ciclos=np.rint(meses*30*np.clip(.35+.075*pantalla+rng.normal(0,.13,N),.2,1.3)).astype(float)
    temperatura=np.clip(30+3*(uso=='Sí')+2*(rapida=='Sí')+rng.normal(0,2.5,N),23,47)
    cargas=rng.integers(0,8,N); descargas=rng.integers(0,8,N)
    salud=np.clip(100-.18*meses-.018*ciclos-.36*np.maximum(temperatura-30,0)-.35*cargas-.45*descargas+rng.normal(0,3.2,N),50,100)
    capacidad=rng.choice([3000,4000,4500,5000,6000],N)
    d=pd.DataFrame(dict(id=[f'BAT-{i:03d}' for i in range(1,N+1)],meses=meses,ciclos=ciclos,temperatura=temperatura.round(1),pantalla=pantalla.round(1),uso_carga=uso,rapida=rapida,cargas_100=cargas,descargas_10=descargas,salud=salud.round(1),capacidad_original=capacidad))
    d['capacidad_actual']=(d.capacidad_original*d.salud/100).round().astype(int)
    idx=rng.permutation(N)
    d.loc[idx[:8],'temperatura']=np.nan; d.loc[idx[8:13],'ciclos']=np.nan
    d.loc[idx[13:17],'temperatura']=[65,70,75,80]
    return pd.concat([d,d.iloc[idx[17:20]]],ignore_index=True)

def tukey(s):
    q1,q3=s.quantile([.25,.75]); iqr=q3-q1
    return q1-1.5*iqr,q3+1.5*iqr

@st.cache_data
def preparar(raw):
    d=raw.drop_duplicates('id').copy(); audit=[]
    for c in ['temperatura','ciclos']:
        faltan=int(d[c].isna().sum()); med=d[c].median(); d[c]=d[c].fillna(med)
        lo,hi=tukey(d[c]); extremos=int(((d[c]<lo)|(d[c]>hi)).sum())
        d[c]=d[c].clip(lo,hi)
        audit.append([LABELS[c],faltan,med,lo,hi,extremos])
    X=d[['meses']]; y=d.salud
    # Predicciones fuera de muestra para comparar cada dispositivo con sus pares.
    d['referencia']=cross_val_predict(LinearRegression(),X,y,cv=KFold(5,shuffle=True,random_state=SEED))
    d['brecha']=d.salud-d.referencia
    limite=float(d.brecha.quantile(.10)); d['prioridad']=np.where(d.brecha<limite,'Revisión prioritaria','Sin alerta relativa')
    return d,pd.DataFrame(audit,columns=['Variable','Imputados','Mediana','Límite inferior','Límite superior','Ajustados']),limite

@st.cache_data
def segmentar(d):
    scaler=StandardScaler(); z=scaler.fit_transform(d[FEATURES]); scores=[]; models={}
    for k in range(2,7):
        m=KMeans(n_clusters=k,random_state=SEED,n_init=20).fit(z); models[k]=m; scores.append((k,silhouette_score(z,m.labels_)))
    k=max(scores,key=lambda x:x[1])[0]; m=models[k]
    out=d.copy(); out['segmento']=m.labels_+1
    return out,pd.DataFrame(scores,columns=['k','Silueta']),k,pd.DataFrame(z,columns=FEATURES),scaler,m

def chart(fig):
    fig.update_layout(template='plotly_white',paper_bgcolor='white',plot_bgcolor='white',font=dict(family='Arial',color=BLUE,size=13),margin=dict(l=20,r=20,t=30,b=25),height=350,legend_title_text='',legend=dict(orientation='h',y=-.22),colorway=COLORS)
    fig.update_xaxes(gridcolor='#EEE9E3'); fig.update_yaxes(gridcolor='#EEE9E3')
    st.plotly_chart(fig,use_container_width=True,config={'displaylogo':False,'modeBarButtonsToRemove':['lasso2d','select2d']})

def heading(num,title,desc):
    st.markdown(f'<div class="kicker">BATTERY INTELLIGENCE / {num}</div>',unsafe_allow_html=True); st.title(title); st.caption(desc); st.divider()

def note(s): st.markdown(f'<div class="note">{s}</div>',unsafe_allow_html=True)
def table(d): st.dataframe(d,use_container_width=True,hide_index=True)
def download(d,name): st.download_button('Descargar CSV',d.to_csv(index=False).encode('utf-8-sig'),name,'text/csv')

raw=generar(); d,audit,limite=preparar(raw); seg,scores,k,z,scaler,km=segmentar(d)
st.sidebar.markdown('## Battery Intelligence')
st.sidebar.caption('Análisis de degradación | Estudio simulado')
page=st.sidebar.radio('Navegación',['Panorama','Datos y ética','Exploración','Preparación','Inferencia','Segmentación','Decisiones'],label_visibility='collapsed')
st.sidebar.divider(); st.sidebar.caption('150 dispositivos · Semilla 42\n\nLos resultados no constituyen un diagnóstico técnico.')

if page=='Panorama':
    heading('01','Estado general de las baterías','Resumen ejecutivo y comparación de dispositivos de antigüedad similar.')
    rango=st.slider('Antigüedad de los dispositivos (meses)',3,36,(3,36)); v=d[d.meses.between(*rango)]
    if v.empty: st.info('No hay dispositivos en este intervalo.'); st.stop()
    a,b,c,e=st.columns(4); a.metric('Dispositivos',len(v)); b.metric('Salud media',f'{v.salud.mean():.1f}%'); c.metric('Ciclos medios',f'{v.ciclos.mean():.0f}'); e.metric('Alertas relativas',int((v.prioridad=='Revisión prioritaria').sum()))
    st.subheader('Capacidad y antigüedad')
    chart(px.scatter(v,x='meses',y='salud',color='prioridad',color_discrete_map={'Revisión prioritaria':ORANGE,'Sin alerta relativa':BLUE},hover_data=['id','ciclos'],labels=LABELS))
    note('Las alertas identifican el 10 % inferior de las diferencias frente a la referencia por antigüedad del conjunto completo. No son un umbral clínico ni técnico.')
    st.subheader('Dispositivos para revisar'); table(v.nsmallest(8,'brecha')[['id','meses','salud','referencia','brecha']].round(1).rename(columns=LABELS))
elif page=='Datos y ética':
    heading('02','Situación y datos','Origen, estructura y alcance del estudio.')
    st.subheader('Pregunta de decisión'); note('¿Qué hábitos de carga se asocian con menor salud de batería y qué dispositivos muestran desgaste superior al esperado para su antigüedad?')
    st.write('Se simulan 150 teléfonos con una semilla fija de 42. La salud se genera mediante una relación hipotética con antigüedad, ciclos, temperatura y hábitos, más ruido aleatorio. Los coeficientes no provienen de mediciones reales.')
    with st.expander('Reglas de simulación'):
        st.code('salud = 100 - 0.18*meses - 0.018*ciclos - 0.36*max(temperatura-30, 0) - 0.35*cargas_100 - 0.45*descargas_10 + ruido',language='python'); st.write('Ruido normal con desviación 3.2; salud limitada entre 50 y 100 %. Capacidad actual = capacidad original × salud / 100.')
    st.subheader('Diccionario de variables'); table(pd.DataFrame([{'Variable':LABELS.get(c,c),'Tipo':'Categórica' if raw[c].dtype=='object' else 'Numérica','Origen':'Derivada' if c=='capacidad_actual' else 'Simulada'} for c in raw.columns]))
    st.subheader('Protocolo ético'); st.write('No se recolectan IMEI, nombres ni datos personales. Los identificadores son ficticios. Se conserva el dataset original y se documentan transformaciones. No se generalizan resultados a marcas o usuarios reales.')
    with st.expander('Consultar datos originales'): table(raw.rename(columns=LABELS)); download(raw,'baterias_original.csv')
elif page=='Exploración':
    heading('03','Exploración descriptiva','Distribuciones, variabilidad y comparación entre hábitos.')
    col=st.selectbox('Variable de análisis',['salud','temperatura','ciclos','pantalla'],format_func=LABELS.get); s=d[col]; lo,hi=tukey(s)
    a,b,c,e=st.columns(4); a.metric('Media',f'{s.mean():.2f}'); b.metric('Mediana',f'{s.median():.2f}'); c.metric('Desv. estándar',f'{s.std():.2f}'); e.metric('Rango',f'{s.max()-s.min():.2f}')
    a,b=st.columns(2)
    with a: st.subheader('Distribución'); chart(px.histogram(d,x=col,nbins=15,labels=LABELS,color_discrete_sequence=[BLUE]))
    with b: st.subheader('Comparación por uso durante carga'); chart(px.box(d,x='uso_carga',y=col,color='uso_carga',points='outliers',labels=LABELS,color_discrete_sequence=[BLUE,BROWN]))
    st.write(f'La media resume el nivel promedio; la mediana representa el centro resistente a extremos. La desviación mide dispersión y el rango la amplitud. Tukey: límites {lo:.2f} y {hi:.2f}.')
    orig=raw.drop_duplicates('id'); l0,h0=tukey(orig[col]); anomalies=orig[(orig[col]<l0)|(orig[col]>h0)]
    st.subheader('Anomalías originales'); st.write(f'{len(anomalies)} observaciones fuera de los límites originales de Tukey. Un extremo no implica automáticamente un error; las temperaturas extremas fueron inyectadas deliberadamente.')
    table(anomalies[['id',col]].rename(columns=LABELS)); means=d.groupby('uso_carga')[col].median(); note(f'Mediana con uso durante carga: {means.get("Sí",float("nan")):.2f}; sin uso: {means.get("No",float("nan")):.2f}. Conviene comparar ambos hábitos y revisar los extremos antes de decidir.')
elif page=='Preparación':
    heading('04','Calidad de los datos','Trazabilidad de los cambios antes del análisis.')
    a,b,c=st.columns(3); a.metric('Filas originales',len(raw)); b.metric('Duplicados retirados',len(raw)-len(d)); c.metric('Filas finales',len(d))
    st.subheader('Registro de transformaciones'); table(audit.round(2)); st.write('Se utiliza mediana por su resistencia a extremos; capping de Tukey para limitar valores extremos sin eliminar dispositivos; Z-score para que las unidades no dominen las distancias de K-means. No se recorta la salud, que es la variable de interés.')
    col=st.selectbox('Comparar variable',['temperatura','ciclos'],format_func=LABELS.get); before=raw.drop_duplicates('id')[col]; after=d[col]
    comp=pd.concat([pd.DataFrame({'Valor':before,'Etapa':'Antes'}),pd.DataFrame({'Valor':after,'Etapa':'Después'})]); chart(px.box(comp,x='Etapa',y='Valor',color='Etapa',color_discrete_sequence=[BROWN,BLUE],points='outliers'))
    table(pd.DataFrame({'Medida':['Media','Mediana','Desviación','Nulos'],'Antes':[before.mean(),before.median(),before.std(),before.isna().sum()],'Después':[after.mean(),after.median(),after.std(),after.isna().sum()]}).round(2))
    with st.expander('Estandarización Z-score'): table(z.describe().round(3).reset_index()); st.write('Media cercana a cero y desviación poblacional igual a uno. Los valores originales se conservan para interpretación.'); download(d,'baterias_limpias.csv')
elif page=='Inferencia':
    heading('05','Relaciones estadísticas','Contrastes e intervalos sobre el escenario simulado completo.')
    tab1,tab2=st.tabs(['Prueba t e intervalo','Regresión y Pearson'])
    with tab1:
        st.subheader('Uso durante la carga y salud de batería'); st.write('H₀: las medias son iguales. H₁: las medias son diferentes. Nivel de significancia: 0.05. Se usa la variante de Welch de la prueba t para no asumir varianzas iguales.')
        x=d.loc[d.uso_carga=='Sí','salud']; y=d.loc[d.uso_carga=='No','salud']; t,p=stats.ttest_ind(x,y,equal_var=False); diff=x.mean()-y.mean(); a=x.var()/len(x); b=y.var()/len(y); se=np.sqrt(a+b); df=(a+b)**2/(a*a/(len(x)-1)+b*b/(len(y)-1)); ci=stats.t.interval(.95,df,loc=diff,scale=se)
        c1,c2,c3=st.columns(3); c1.metric('Diferencia de medias',f'{diff:.2f} pp'); c2.metric('Valor p',f'{p:.4g}'); c3.metric('IC 95 %',f'[{ci[0]:.2f}, {ci[1]:.2f}]')
        chart(px.box(d,x='uso_carga',y='salud',color='uso_carga',labels=LABELS,color_discrete_sequence=[BLUE,BROWN]))
        note(('Se rechaza H₀.' if p<.05 else 'No se rechaza H₀.')+' El intervalo estima la diferencia de medias (Sí menos No) bajo el modelo simulado. No demuestra causalidad.')
        with st.expander('Supuestos y limitaciones'):
            st.write(f'Shapiro-Wilk: p Sí = {stats.shapiro(x).pvalue:.4f}; p No = {stats.shapiro(y).pvalue:.4f}. Levene: p = {stats.levene(x,y).pvalue:.4f}. Tamaños: {len(x)} y {len(y)}. Dispositivos generados independientemente, sin duplicados. Welch tolera varianzas distintas; la normalidad se revisa con Shapiro y gráficos. La antigüedad puede confundir la comparación.')
    with tab2:
        st.subheader('Ciclos de carga y salud'); r=stats.linregress(d.ciclos,d.salud); pred=r.intercept+r.slope*d.ciclos; resid=d.salud-pred
        a,b,c=st.columns(3); a.metric('Pearson r',f'{r.rvalue:.3f}'); b.metric('R²',f'{r.rvalue**2:.3f}'); c.metric('Valor p',f'{r.pvalue:.3g}')
        fig=px.scatter(d,x='ciclos',y='salud',labels=LABELS,color_discrete_sequence=[BLUE]); xx=np.array([d.ciclos.min(),d.ciclos.max()]); fig.add_scatter(x=xx,y=r.intercept+r.slope*xx,mode='lines',name='Ajuste lineal',line=dict(color=ORANGE,width=3)); chart(fig)
        note(f'Por cada 100 ciclos adicionales, el modelo estima un cambio de {100*r.slope:.2f} puntos porcentuales de salud. R² representa la proporción de variación explicada por el ajuste lineal. La asociación fue incorporada en la simulación.')
        with st.expander('Diagnóstico de residuos'):
            fig=px.scatter(x=pred,y=resid,labels={'x':'Salud ajustada','y':'Residuo'},color_discrete_sequence=[BROWN]); fig.add_hline(y=0,line_color=ORANGE); chart(fig); st.write(f'Shapiro de residuos: p = {stats.shapiro(resid).pvalue:.4f}. Revisar curvatura y dispersión constante en el gráfico. La independencia proviene del diseño de simulación; la regresión simple no controla antigüedad ni temperatura.')
elif page=='Segmentación':
    heading('06','Perfiles de dispositivos','K-means sobre variables estandarizadas; selección por silueta.')
    a,b=st.columns(2); a.metric('Grupos seleccionados',k); b.metric('Silueta máxima',f'{scores.Silueta.max():.3f}')
    chart(px.line(scores,x='k',y='Silueta',markers=True,color_discrete_sequence=[BLUE])); st.write('Se elige el mayor coeficiente entre k=2 y k=6. Valores cercanos a cero indican solapamiento; no se presupone una separación perfecta.')
    profiles=seg.groupby('segmento')[FEATURES+['brecha']].mean(); order=profiles.salud.sort_values().index.tolist(); names={g:f'Perfil {i+1} · '+('Menor capacidad' if i==0 else 'Mayor capacidad' if i==len(order)-1 else 'Capacidad intermedia') for i,g in enumerate(order)}
    view=seg.assign(perfil=seg.segmento.map(names)); chart(px.scatter(view,x='ciclos',y='salud',color='perfil',hover_data=['id','temperatura'],labels=LABELS,color_discrete_sequence=COLORS))
    st.caption('Proyección en dos variables; K-means utiliza siete características.')
    for g in order:
        p=profiles.loc[g]; count=int((seg.segmento==g).sum()); action='Priorizar revisión técnica de capacidad y antigüedad.' if g==order[0] else 'Mantener seguimiento periódico.' if g==order[-1] else ('Revisar condiciones térmicas de carga.' if p.temperatura>d.temperatura.mean() else 'Revisar frecuencia de ciclos y hábitos de descarga.')
        with st.expander(f'{names[g]} | {count} dispositivos'):
            st.write(f'Salud media {p.salud:.1f} %, antigüedad {p.meses:.1f} meses, temperatura {p.temperatura:.1f} °C y {p.ciclos:.0f} ciclos. {action}'); table(p.rename(index=LABELS).round(2).rename('Centroide en unidades originales').reset_index())
    download(view,'baterias_segmentadas.csv')
else:
    heading('07','Decisiones y evaluación','Comparación orientativa con la referencia de la población sintética.')
    st.subheader('Evaluador de un dispositivo'); st.caption('Introduce una salud observada para compararla con el modelo por antigüedad. No predice fallas ni reemplaza un diagnóstico.')
    a,b=st.columns(2)
    with a: meses=st.slider('Antigüedad (meses)',3,36,18); salud=st.slider('Salud observada (%)',50,100,84)
    with b: cap=st.selectbox('Capacidad original (mAh)',[3000,4000,4500,5000,6000],index=3)
    model=LinearRegression().fit(d[['meses']],d.salud); ref=float(model.predict(pd.DataFrame({'meses':[meses]}))[0]); gap=salud-ref
    a,b,c=st.columns(3); a.metric('Referencia simulada',f'{ref:.1f}%'); b.metric('Diferencia',f'{gap:+.1f} pp'); c.metric('Capacidad estimada',f'{cap*salud/100:.0f} mAh')
    chart(px.bar(x=['Observada','Referencia'],y=[salud,ref],color=['Observada','Referencia'],color_discrete_sequence=[BLUE,ORANGE],labels={'x':'','y':'Salud (%)'}).update_yaxes(range=[0,100]))
    note('Diferencia inferior al umbral relativo: considerar revisión técnica.' if gap<limite else 'La diferencia no activa la alerta relativa de este escenario.')
    st.subheader('Recomendaciones sustentadas'); alerts=d[d.prioridad=='Revisión prioritaria']; st.write(f'Se identificaron {len(alerts)} dispositivos con diferencias inferiores a {limite:.2f} pp. Su temperatura media es {alerts.temperatura.mean():.1f} °C frente a {d.temperatura.mean():.1f} °C en el conjunto. Priorizar la revisión de estos registros y comprobar sus condiciones de carga antes de atribuir causas.'); st.write('El modelo de referencia usa antigüedad únicamente; la alerta es relativa y se define por el percentil 10 de residuos fuera de muestra. Para una aplicación real se requieren mediciones longitudinales, validación externa y criterios del fabricante.')
