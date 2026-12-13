/*---------------------------------------------------------------------------
  churn_model.sas  -  illustrative LEGACY churn model, as often found in SAS shops.
  Monthly batch: DATA step features -> PROC LOGISTIC -> scored table for the CRM.
  Translation to Databricks: churn_model_pyspark.py (same folder).
---------------------------------------------------------------------------*/
libname raw  '/data/raw';
libname mart '/data/mart';

%let ref_date = '01JAN2016'd;   /* snapshot date */

/* 1. Feature preparation (DATA step) */
data mart.client_clean;
  set raw.client_data;

  if channel_sales = 'MISSING' then channel_sales = 'unknown';

  activ = input(date_activ, yymmdd10.);
  dend  = input(date_end,  yymmdd10.);
  format activ dend date9.;

  /* INTCK counts month BOUNDARIES crossed, not full months elapsed */
  tenure_months = intck('month', activ, &ref_date);
  months_to_end = intck('month', &ref_date, dend);

  has_gas_flag = (has_gas = 't');

  /* SAS: division by zero gives a missing value (.) plus a note, not an error */
  if cons_12m > 0 then cons_ratio = cons_last_month / (cons_12m / 12);

  keep id churn tenure_months months_to_end has_gas_flag cons_12m cons_ratio
       margin_net_pow_ele net_margin pow_max channel_sales;
run;

proc sort data=mart.client_clean nodupkey;
  by id;
run;

/* 2. Model: unpenalised logistic regression, reference coding for the channel.
      NB: rows with ANY missing predictor are silently dropped (listwise deletion). */
proc logistic data=mart.client_clean outmodel=mart.churn_logit;
  class channel_sales (param=ref ref='unknown');
  model churn(event='1') = tenure_months months_to_end has_gas_flag cons_12m cons_ratio
                           margin_net_pow_ele net_margin pow_max channel_sales;
run;

/* 3. Scoring */
proc logistic inmodel=mart.churn_logit;
  score data=mart.client_clean out=mart.churn_scores;
run;
