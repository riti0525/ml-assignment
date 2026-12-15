# %% 데이터 불러오기
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import KFold, cross_val_predict
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

root = Path(__file__).resolve().parent
out = root / 'results'
out.mkdir(exist_ok=True)

# No는 배합 번호라서 인덱스로 사용
df = pd.read_csv(root / 'data/slump_test.data', index_col=0)
df = df.sort_index()
df = df.rename(columns={df.columns[-1]:'target'})

print(df.shape)
print(df.head(3).T)

# %% 입력 변수, 학습 데이터 확인
# 배합 후에 측정하는 SLUMP, FLOW는 빼고 재료 7개만 사용
cols = ['Cement', 'Slag', 'Fly ash', 'Water', 'SP', 'Coarse Aggr.', 'Fine Aggr.']

print('결측치', df.isna().sum().sum())
print('중복 배합', df.duplicated(cols).sum())

# UCI에서 처음 78개에 나중에 25개를 추가했다고 해서 번호순으로 나눴다
train = df.loc[:78].copy()
test = df.loc[79:].copy()
print(train.shape, test.shape)
print(train.target.describe().round(3))

# 물의 양이 같은 배합들의 강도가 얼마나 다른지 확인
print(train.loc[train.Water == 210, ['Water','Cement','Slag','Fly ash','target']])

# %% 변수 하나 추가
# 시멘트, 슬래그, 플라이애시를 더한 양에 비해 물이 얼마나 들어갔는지 계산
for data in [train, test]:
    binder = data['Cement'] + data['Slag'] + data['Fly ash']
    data['wb'] = data['Water'] / binder

print(train.loc[[1,46,63], ['Water', 'wb', 'target']].round(3))
print(train[['Water','wb','target']].corr().round(3))

# 두 그래프의 y축은 같게 두고 비교
fig, ax = plt.subplots(1, 2, figsize=(10,3.5), sharey=True)
for i, col in enumerate(['Water','wb']):
    ax[i].scatter(train[col], train.target, s=30, color='black', alpha=0.72)
    ax[i].spines[['right','top']].set_visible(False)
    ax[i].tick_params(labelsize=12)
ax[0].set_xlabel('Water (kg/m³)', fontsize=14)
ax[1].set_xlabel('Water / Binder', fontsize=14)
ax[0].set_ylabel('Strength (MPa)', fontsize=14)
plt.tight_layout()
plt.savefig(out / 'water.png', dpi=180)
plt.show()
plt.close()

# %% 모델별 MAE 비교
# 처음에 한 번만 섞고 같은 5개 폴드로 계속 비교
idx = np.random.default_rng(42).permutation(len(train))
train = train.iloc[idx]
y = train['target']
kf = KFold(n_splits=5)

# Ridge는 각 폴드에서 학습용 데이터만으로 표준화
models = {
    'Linear': LinearRegression(),
    'Ridge': make_pipeline(StandardScaler(), Ridge(alpha=0.01)),
    'RF': RandomForestRegressor(n_estimators=200, random_state=42),
    'GBR': GradientBoostingRegressor(n_estimators=400, max_depth=2,
                                     learning_rate=0.05, random_state=42)
}

# 원래 7개로 한 번, wb까지 넣고 한 번 더
score = []
for name, model in models.items():
    tmp = []
    for c in [cols, cols + ['wb']]:
        X = train[c]
        # 각 행이 검증 데이터일 때 예측한 값만 모아서 MAE 계산
        pred = cross_val_predict(model, X, y, cv=kf)
        tmp.append(mean_absolute_error(y, pred))
    score.append(tmp)

score = pd.DataFrame(score, index=models.keys(), columns=['original','with_wb'])
print(score.round(4))
score.to_csv(out / 'cv.csv')

# %% 변수 추가 전후 비교
ax = score.plot.bar(figsize=(9,3.5), color=['#cccccc','black'], edgecolor='black',
                    rot=0, width=0.65, fontsize=13)
ax.set_ylabel('MAE (MPa)', fontsize=14)
ax.set_ylim(0, 3.7)
ax.legend(['7 features','7 features + W/B'], frameon=False, ncol=2, fontsize=12)
ax.spines[['top','right']].set_visible(False)
for b in ax.containers:
    ax.bar_label(b, fmt='%.2f', padding=3, fontsize=12)
plt.tight_layout()
plt.savefig(out / 'cv.png', dpi=180)
plt.show()
plt.close()

# %% 부스팅 설정 바꿔보기
# 트리 깊이와 개수를 바꾸고 learning_rate는 고정했다
X = train[cols + ['wb']]
result = []
for d in [1,2,3,4]:
    for n in [100,200,400]:
        model = GradientBoostingRegressor(max_depth=d, n_estimators=n,
                                          learning_rate=0.05, random_state=42)
        pred = cross_val_predict(model, X, y, cv=kf)
        result.append([d, n, mean_absolute_error(y, pred)])

result = pd.DataFrame(result, columns=['depth', 'n', 'MAE'])
result = result.sort_values('MAE')
print(result.round(4).to_string(index=False))
result.to_csv(out / 'tuning.csv', index=False)

# %% 최종 예측
# 교차검증에서 MAE가 제일 작았던 설정을 가져와서 78개 전체로 다시 학습
best = result.iloc[0]
model = GradientBoostingRegressor(max_depth=int(best['depth']), n_estimators=int(best['n']),
                                  learning_rate=0.05, random_state=42)
model.fit(X, y)
pred = model.predict(test[cols + ['wb']])

# 같은 25개에 학습 데이터의 중앙값만 넣은 경우와 비교
y_test = test['target']
base = np.repeat(y.median(), len(test))
base_mae = mean_absolute_error(y_test, base)
mae = mean_absolute_error(y_test, pred)

print('Baseline MAE', round(base_mae,4))
print('Test MAE', round(mae,4))
print('감소율', round((1 - mae/base_mae)*100,2), '%')
print('RMSE', round(np.sqrt(np.mean((y_test-pred)**2)),4))
print('R2', round(r2_score(y_test,pred),4))

# %% 예측이 많이 틀린 배합 확인
# 양수면 과대 예측, 음수면 과소 예측
check = pd.DataFrame({'actual':y_test, 'pred':pred})
check['error'] = check.pred - check.actual
check['abs_error'] = check.error.abs()
print('과대 예측', (check.error>0).sum(), '건')
print('평균 오차', round(check.error.mean(),4))
print(check.nlargest(5, 'abs_error').round(3))
print(check.nsmallest(1, 'abs_error').round(3))
check.to_csv(out / 'predictions.csv')

# 대각선 위쪽에 있을수록 실제보다 높게 예측한 것
plt.figure(figsize=(5,4.2))
plt.plot([24,53], [24,53], '--', color='0.45', linewidth=1.2, zorder=0)
plt.scatter(y_test, pred, color='black', s=34)
for no in [check.abs_error.idxmax(), check.abs_error.idxmin()]:
    offset = (-28, 10) if no == check.abs_error.idxmax() else (24, -17)
    plt.annotate(str(no), (y_test.loc[no],check.loc[no,'pred']),
                 xytext=offset, textcoords='offset points', fontsize=12,
                 arrowprops=dict(arrowstyle='-', color='black'))
plt.xlabel('Actual (MPa)', fontsize=13)
plt.ylabel('Predicted (MPa)', fontsize=13)
plt.axis('equal')
plt.xticks(fontsize=11)
plt.yticks(fontsize=11)
plt.tight_layout()
plt.savefig(out / 'prediction.png', dpi=180)
plt.show()
plt.close()

