import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

# 设置漂亮的 seaborn 绘图风格
sns.set_theme(style="whitegrid")

print("正在加载第一步预处理后的数据...")
# 读取我们在第一步保存的干净文本数据
df = pd.read_csv('D:/code/C++/Python/垃圾邮件过滤/processed_spam_data.csv')

# 清洗过程中有些仅含标点的邮件可能会变为空值，安全起见先剔除空行
df = df.dropna(subset=['clean_text'])

# ==========================================
# 图表 1：类别分布饼图
# ==========================================
print("正在绘制：图表 1 (类别分布饼图)...")
plt.figure(figsize=(8, 6))

# 统计 ham 和 spam 的数量
label_counts = df['label'].value_counts()
# 绘制饼图，突出显示垃圾邮件 (explode=(0, 0.1))
plt.pie(label_counts, labels=['Ham (Normal Mails)', 'Spam (Junk Mails)'], autopct='%1.1f%%',
        colors=['#66b3ff', '#ff9999'], startangle=90, explode=(0, 0.1), shadow=True)

plt.title('Distribution of Ham vs Spam Mails', fontsize=16, fontweight='bold')
plt.savefig('D:/code/C++/Python/垃圾邮件过滤/plot_1_distribution.png', dpi=300) # 保存为高清图片，dpi=300 适合放到 Word 报告里
plt.close()

# ==========================================
# 图表 2：邮件文本长度对比直方图
# ==========================================
print("正在绘制：图表 2 (文本长度分布图)...")
# 计算每封邮件清洗后的单词数量，新增一列 'word_count'
df['word_count'] = df['clean_text'].apply(lambda x: len(str(x).split()))

plt.figure(figsize=(10, 6))
# 绘制直方图，用不同颜色区分正常邮件和垃圾邮件
sns.histplot(data=df, x='word_count', hue='label', bins=50, kde=True,
             palette={'ham': '#66b3ff', 'spam': '#ff9999'})

plt.title('Word Count Distribution: Ham vs Spam', fontsize=16, fontweight='bold')
plt.xlabel('Number of Words in Mail', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
# 因为大部分邮件比较短，我们把横坐标限制在 0-100 之间，让对比更清晰
plt.xlim(0, 100) 
plt.savefig('D:/code/C++/Python/垃圾邮件过滤/plot_2_length_distribution.png', dpi=300)
plt.close()

# ==========================================
# 图表 3：垃圾邮件和正常邮件的词云图 (高分利器)
# ==========================================
print("正在绘制：图表 3 (对比词云图)...")
# 将所有正常邮件拼接成一个长字符串，垃圾邮件同理
ham_text = " ".join(text for text in df[df['label'] == 'ham']['clean_text'])
spam_text = " ".join(text for text in df[df['label'] == 'spam']['clean_text'])

# 创建一个 1x2 的大画布，左边放正常邮件词云，右边放垃圾邮件词云
plt.figure(figsize=(16, 8))

# 绘制正常邮件词云 (蓝色系)
wordcloud_ham = WordCloud(width=800, height=400, background_color='white', 
                          colormap='Blues', max_words=100).generate(ham_text)
plt.subplot(1, 2, 1)
plt.imshow(wordcloud_ham, interpolation='bilinear')
plt.title('Word Cloud - Ham (Normal)', fontsize=20, fontweight='bold')
plt.axis('off') # 不显示坐标轴

# 绘制垃圾邮件词云 (红色系)
wordcloud_spam = WordCloud(width=800, height=400, background_color='white', 
                           colormap='Reds', max_words=100).generate(spam_text)
plt.subplot(1, 2, 2)
plt.imshow(wordcloud_spam, interpolation='bilinear')
plt.title('Word Cloud - Spam', fontsize=20, fontweight='bold')
plt.axis('off')

plt.tight_layout()
plt.savefig('D:/code/C++/Python/垃圾邮件过滤/plot_3_wordclouds.png', dpi=300)
plt.close()

print("\n🎉 全部绘制完成！三张高清图片已保存到 VS Code 左侧目录，请直接点击查看。")