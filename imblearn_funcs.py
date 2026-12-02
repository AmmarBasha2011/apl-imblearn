"""مولّد تلقائياً — مكتبة imblearn لـ APL.

معالجة عدم توازن البيانات.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية imblearn، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

IMBLEARN_FUNCS = {
    "إمباليرن_أساس_أساس_سامبلير": "imblearn.base.BaseSampler",
    "إمباليرن_أساس_أساس_سامبلير_فيت": "imblearn.base.BaseSampler.fit",
    "إمباليرن_أساس_أساس_سامبلير_فيت_ريسامبل": "imblearn.base.BaseSampler.fit_resample",
    "إمباليرن_أساس_سامبلير_ميكسين": "imblearn.base.SamplerMixin",
    "إمباليرن_أساس_سامبلير_ميكسين_فيت": "imblearn.base.SamplerMixin.fit",
    "إمباليرن_أساس_سامبلير_ميكسين_فيت_ريسامبل": "imblearn.base.SamplerMixin.fit_resample",
    "إمباليرن_أساس_فونكتيون_سامبلير": "imblearn.base.FunctionSampler",
    "إمباليرن_أساس_فونكتيون_سامبلير_فيت": "imblearn.base.FunctionSampler.fit",
    "إمباليرن_أساس_فونكتيون_سامبلير_فيت_ريسامبل": "imblearn.base.FunctionSampler.fit_resample",
    "إمباليرن_أساس_هل_سامبلير": "imblearn.base.is_sampler",
    "إمباليرن_بيبيلين_بيبيلين": "imblearn.pipeline.Pipeline",
    "إمباليرن_بيبيلين_بيبيلين_بريديكت": "imblearn.pipeline.Pipeline.predict",
    "إمباليرن_بيبيلين_بيبيلين_بريديكت_بروبا": "imblearn.pipeline.Pipeline.predict_proba",
    "إمباليرن_بيبيلين_بيبيلين_بريديكت_سجل_بروبا": "imblearn.pipeline.Pipeline.predict_log_proba",
    "إمباليرن_بيبيلين_بيبيلين_ترانسفورم": "imblearn.pipeline.Pipeline.transform",
    "إمباليرن_بيبيلين_بيبيلين_جلب_ميتاداتا_راوتينج": "imblearn.pipeline.Pipeline.get_metadata_routing",
    "إمباليرن_بيبيلين_بيبيلين_ديسيسيون_فونكتيون": "imblearn.pipeline.Pipeline.decision_function",
    "إمباليرن_بيبيلين_بيبيلين_سكور": "imblearn.pipeline.Pipeline.score",
    "إمباليرن_بيبيلين_بيبيلين_سكور_سامبليس": "imblearn.pipeline.Pipeline.score_samples",
    "إمباليرن_بيبيلين_بيبيلين_ضبط_سكور_ريكويست": "imblearn.pipeline.Pipeline.set_score_request",
    "إمباليرن_بيبيلين_بيبيلين_فيت": "imblearn.pipeline.Pipeline.fit",
    "إمباليرن_بيبيلين_بيبيلين_فيت_بريديكت": "imblearn.pipeline.Pipeline.fit_predict",
    "إمباليرن_بيبيلين_بيبيلين_فيت_ترانسفورم": "imblearn.pipeline.Pipeline.fit_transform",
    "إمباليرن_بيبيلين_بيبيلين_فيت_ريسامبل": "imblearn.pipeline.Pipeline.fit_resample",
    "إمباليرن_بيبيلين_بيبيلين_ينفيرس_ترانسفورم": "imblearn.pipeline.Pipeline.inverse_transform",
    "إمباليرن_بيبيلين_ماك_بيبيلين": "imblearn.pipeline.make_pipeline",
    "إمباليرن_كسول_لودير": "imblearn.LazyLoader",
    "إمباليرن_ميتريكس_بيرويس_قيمة_فرق_متري": "imblearn.metrics.pairwise.ValueDifferenceMetric",
    "إمباليرن_ميتريكس_بيرويس_قيمة_فرق_متري_بيرويس": "imblearn.metrics.pairwise.ValueDifferenceMetric.pairwise",
    "إمباليرن_ميتريكس_بيرويس_قيمة_فرق_متري_فيت": "imblearn.metrics.pairwise.ValueDifferenceMetric.fit",
    "إمباليرن_وتيلس_ديبريكاتيون_ديبريكات_باراميتير": "imblearn.utils.deprecation.deprecate_parameter",
    "إمباليرن_وتيلس_يستيماتور_تشيكس_باراميتريز_ويث_تشيكس": "imblearn.utils.estimator_checks.parametrize_with_checks",
    "إمباليرن_وتيلس_يستيماتور_تشيكس_تشيك_بارام_فاليداتيون": "imblearn.utils.estimator_checks.check_param_validation",
    "إمباليرن_وتيلس_يستيماتور_تشيكس_تشيك_تارجيت_نوع": "imblearn.utils.estimator_checks.check_target_type",
    "إمباليرن_وتيلس_يستيماتور_تشيكس_تشيك_داتافرام_كولومن_ناميس_كونسيستينسي": "imblearn.utils.estimator_checks.check_dataframe_column_names_consistency",
    "إمباليرن_وتيلس_يستيماتور_تشيكس_تشيك_سامبلير_جلب_فيتور_ناميس_اوت": "imblearn.utils.estimator_checks.check_sampler_get_feature_names_out",
    "إمباليرن_وتيلس_يستيماتور_تشيكس_تشيك_سامبلير_جلب_فيتور_ناميس_اوت_بانداس": "imblearn.utils.estimator_checks.check_sampler_get_feature_names_out_pandas",
    "إمباليرن_وتيلس_يستيماتور_تشيكس_تشيك_سامبليرس_2_د_تارجيت": "imblearn.utils.estimator_checks.check_samplers_2d_target",
    "إمباليرن_وتيلس_يستيماتور_تشيكس_تشيك_سامبليرس_بانداس": "imblearn.utils.estimator_checks.check_samplers_pandas",
    "إمباليرن_وتيلس_يستيماتور_تشيكس_تشيك_سامبليرس_بانداس_سبارس": "imblearn.utils.estimator_checks.check_samplers_pandas_sparse",
    "إمباليرن_وتيلس_يستيماتور_تشيكس_تشيك_سامبليرس_بريسيرف_دتيب": "imblearn.utils.estimator_checks.check_samplers_preserve_dtype",
    "إمباليرن_وتيلس_يستيماتور_تشيكس_تشيك_سامبليرس_سامبلينج_ستراتيجي_فيت_ريسامبل": "imblearn.utils.estimator_checks.check_samplers_sampling_strategy_fit_resample",
    "إمباليرن_وتيلس_يستيماتور_تشيكس_تشيك_سامبليرس_سبارس": "imblearn.utils.estimator_checks.check_samplers_sparse",
    "إمباليرن_وتيلس_يستيماتور_تشيكس_تشيك_سامبليرس_عينة_ينديسيس": "imblearn.utils.estimator_checks.check_samplers_sample_indices",
    "إمباليرن_وتيلس_يستيماتور_تشيكس_تشيك_سامبليرس_فيت": "imblearn.utils.estimator_checks.check_samplers_fit",
    "إمباليرن_وتيلس_يستيماتور_تشيكس_تشيك_سامبليرس_فيت_ريسامبل": "imblearn.utils.estimator_checks.check_samplers_fit_resample",
    "إمباليرن_وتيلس_يستيماتور_تشيكس_تشيك_سامبليرس_قائمة": "imblearn.utils.estimator_checks.check_samplers_list",
    "إمباليرن_وتيلس_يستيماتور_تشيكس_تشيك_سامبليرس_مولتيكلاس_وفا": "imblearn.utils.estimator_checks.check_samplers_multiclass_ova",
    "إمباليرن_وتيلس_يستيماتور_تشيكس_تشيك_سامبليرس_نان": "imblearn.utils.estimator_checks.check_samplers_nan",
    "إمباليرن_وتيلس_يستيماتور_تشيكس_تشيك_سامبليرس_نص": "imblearn.utils.estimator_checks.check_samplers_string",
    "إمباليرن_وتيلس_يستيماتور_تشيكس_تشيك_سامبليرس_واحد_لابيل": "imblearn.utils.estimator_checks.check_samplers_one_label",
    "إمباليرن_وتيلس_يستيماتور_تشيكس_تشيك_كلاسيفير_عند_مولتيلابيل_ور_مولتياوتبوت_تارجيتس": "imblearn.utils.estimator_checks.check_classifier_on_multilabel_or_multioutput_targets",
    "إمباليرن_وتيلس_يستيماتور_تشيكس_تشيك_كلاسيفيرس_ويث_ينكوديد_لابيلس": "imblearn.utils.estimator_checks.check_classifiers_with_encoded_labels",
    "إمباليرن_وتيلس_يستيماتور_تشيكس_عينة_داتاسيت_جينيراتور": "imblearn.utils.estimator_checks.sample_dataset_generator",
    "إمباليرن_وتيلس_يستيماتور_تشيكس_يستيماتور_تشيكس_جينيراتور": "imblearn.utils.estimator_checks.estimator_checks_generator",
    "إمباليرن_وفير_سامبلينج_أساس_أساس_وفير_سامبلير": "imblearn.over_sampling.base.BaseOverSampler",
    "إمباليرن_وندير_سامبلينج_أساس_أساس_كلينينج_سامبلير": "imblearn.under_sampling.base.BaseCleaningSampler",
    "إمباليرن_وندير_سامبلينج_أساس_أساس_وندير_سامبلير": "imblearn.under_sampling.base.BaseUnderSampler",
    "إمباليرن_يكسيبتيونس_ريس_يسينستانك_خطأ": "imblearn.exceptions.raise_isinstance_error",
}

IMBLEARN_CONSTS = {
}

IMPORT_MODULES = ['imblearn', 'imblearn.base', 'imblearn.exceptions', 'imblearn.metrics.pairwise', 'imblearn.over_sampling.base', 'imblearn.pipeline', 'imblearn.under_sampling.base', 'imblearn.utils.deprecation', 'imblearn.utils.estimator_checks']
IMPORT_CHECK = r"(?<![\w.])(?:imblearn)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

IMBLEARN_HELP = [
    "# imblearn - معالجة عدم توازن البيانات",
]

_IMBLEARN_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _imblearn_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in IMBLEARN_CONSTS:
        return IMBLEARN_CONSTS[word]
    if word in IMBLEARN_FUNCS:
        return IMBLEARN_FUNCS[word] + (open_paren or "")
    return match.group(0)


def IMBLEARN_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _IMBLEARN_TOKEN.sub(_imblearn_replace, text)
